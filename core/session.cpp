#include "core/session.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "cuda/gpu.hpp"

namespace ms {

Session::Session(int level, std::array<double, 4> m, unsigned threads) : level_(level), m_(m), pool_(threads) {
    if (level < 0 || level > 5) throw std::runtime_error("level must be 0..5");
}

int Session::add_sensor(std::string data, int w, int h, int bits, std::string fmt, std::string codec, double sx,
                        double sy, bool moving, int row, int col) {
    Tile* t;
    int id;
    {
        std::lock_guard<std::mutex> lk(add_m_);
        id = int(tiles_.size());
        tiles_.push_back(std::make_unique<Tile>());
        t = tiles_.back().get();
    }
    t->id = id; t->sx = sx; t->sy = sy; t->moving = moving; t->row = row; t->col = col;
    t->full_w = w; t->full_h = h;
    const int level = std::max(1, level_);
    pool_.submit([t, data = std::move(data), w, h, bits, fmt = std::move(fmt), codec = std::move(codec), level] {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            auto px = unpack(reinterpret_cast<const uint8_t*>(data.data()), data.size(), w, h, bits, codec);
            prepare_tile(*t, sensor_to_rgb(px, w, h, bits, fmt, level));
            // read only after wait(): the pool's synchronisation publishes it
            t->prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        } catch (const std::exception& e) {
            t->error = e.what();
            t->failed = true;
        }
    });
    return id;
}

int Session::add_image(std::vector<uint8_t> data, int w, int h, int channels, int bps, double sx, double sy,
                       bool moving, int row, int col) {
    Tile* t;
    int id;
    {
        std::lock_guard<std::mutex> lk(add_m_);
        id = int(tiles_.size());
        tiles_.push_back(std::make_unique<Tile>());
        t = tiles_.back().get();
    }
    t->id = id; t->sx = sx; t->sy = sy; t->moving = moving; t->row = row; t->col = col;
    t->full_w = w; t->full_h = h;
    const int level = level_;
    pool_.submit([t, data = std::move(data), w, h, channels, bps, level] {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            prepare_tile(*t, image_to_rgb(data.data(), w, h, channels, bps, level));
            t->prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        } catch (const std::exception& e) {
            t->error = e.what();
            t->failed = true;
        }
    });
    return id;
}

void Session::wait() { pool_.wait(); }

size_t Session::pending() const {
    size_t n = 0;
    for (auto& t : tiles_) n += !t->ready && !t->failed;
    return n;
}

std::vector<Vec2> Session::predicted() const {
    const double s = 1.0 / double(1 << level_);
    std::vector<Vec2> p(tiles_.size());
    for (size_t k = 0; k < tiles_.size(); ++k) {
        const Tile& t = *tiles_[k];
        const double fx = m_[0] * t.sx + m_[1] * t.sy, fy = m_[2] * t.sx + m_[3] * t.sy;  // full-res px
        p[k] = {fx * s - 0.5 * t.w, fy * s - 0.5 * t.h};
    }
    return p;
}

std::vector<const Tile*> Session::ready_tiles() const {
    std::vector<const Tile*> v;
    for (auto& t : tiles_) if (t->ready) v.push_back(t.get());
    return v;
}

const std::vector<Edge>& Session::register_pairs(const RegParams& p, const std::string& backend) {
    wait();
    const auto pred = predicted();
    const int n = int(tiles_.size());
    edges_.clear();
    int w0 = -1, h0 = -1;
    bool same_size = true;
    for (int i = 0; i < n; ++i) {
        const Tile& a = *tiles_[i];
        if (!a.ready) continue;
        if (w0 < 0) { w0 = a.w; h0 = a.h; }
        same_size = same_size && a.w == w0 && a.h == h0;
        for (int j = i + 1; j < n; ++j) {
            const Tile& b = *tiles_[j];
            if (!b.ready || a.w != b.w || a.h != b.h) continue;
            Edge e;
            e.i = i; e.j = j;
            e.pred_x = pred[j][0] - pred[i][0];
            e.pred_y = pred[j][1] - pred[i][1];
            if (p.gated) {
                const double ow = a.w - std::max(0.0, std::abs(e.pred_x) - p.search_px);
                const double oh = a.h - std::max(0.0, std::abs(e.pred_y) - p.search_px);
                if (ow <= 0 || oh <= 0 || ow * oh < p.min_overlap * a.w * a.h) continue;
            }
            edges_.push_back(e);
        }
    }
    // Each frame's spectrum is computed once and freed after its last pair (Blattner et al. 2014):
    // pairs sorted by their later frame keep only a band of spectra alive.
    std::sort(edges_.begin(), edges_.end(), [](const Edge& x, const Edge& y) {
        return std::max(x.i, x.j) != std::max(y.i, y.j) ? std::max(x.i, x.j) < std::max(y.i, y.j) : x.i < y.i;
    });
    if (backend != "cpu" && backend != "cuda" && backend != "auto")
        throw std::runtime_error("backend must be cpu, cuda or auto");
    backend_note_.clear();
    if (backend != "cpu" && !edges_.empty()) {
        std::string why;
        cuda::Gpu* g = cuda::gpu(&why);
        if (g && !same_size) why = "frames of different sizes";
        if (g && same_size) {
            try {
                register_gpu(p, g);
                return edges_;
            } catch (const std::exception& e) {
                why = e.what();
                for (auto& e2 : edges_) { e2.found = false; e2.ncc = 0; }
            }
        }
        if (backend == "cuda") throw std::runtime_error("CUDA backend unavailable: " + why);
        backend_note_ = why;
    }
    register_cpu(p);
    return edges_;
}

void Session::register_gpu(const RegParams& p, void* gptr) {
    auto* g = static_cast<cuda::Gpu*>(gptr);
    std::vector<const Tile*> ts(tiles_.size());
    for (size_t k = 0; k < tiles_.size(); ++k) ts[k] = tiles_[k].get();
    const int k = p.peaks;
    // GPU: FFTs, cross-power, peaks of batch b+1 while the CPU pool picks and refines batch b (NCC).
    cuda::BatchStats st;
    cuda::gpu_peaks(g, ts, edges_, k, [&](size_t e0, size_t e1, const std::vector<int>& pk) {
        auto peaks = std::make_shared<std::vector<int>>(pk);
        const size_t chunk = std::max<size_t>(1, (e1 - e0) / pool_.size());
        for (size_t c0 = e0; c0 < e1; c0 += chunk)
            pool_.submit([this, peaks, e0, c0, c1 = std::min(e1, c0 + chunk), k, p] {
                for (size_t e = c0; e < c1; ++e) {
                    Edge& ed = edges_[e];
                    choose_from_peaks(*tiles_[ed.i], *tiles_[ed.j], peaks->data() + (e - e0) * k, k, ed, p);
                }
            });
    }, &st);
    const auto tw = std::chrono::steady_clock::now();
    pool_.wait();   // the last batches' NCC
    const double tail_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
    const auto dev = cuda::device_info(g);
    backend_used_ = "cuda";
    backend_note_ = dev.name + " (sm_" + std::to_string(dev.cc_major) + std::to_string(dev.cc_minor) + "), " +
                    std::to_string(st.pairs) + " pairs in " + std::to_string(st.batches) + " batches of " +
                    std::to_string(st.pairs_per_batch) + ", " + std::to_string(st.ffts) + " FFTs, " +
                    std::to_string(st.slots) + " spectrum slots, " + std::to_string(st.evictions) + " evictions; " +
                    "setup " + std::to_string(int(st.setup_ms)) + " ms, GPU " + std::to_string(int(st.gpu_ms)) +
                    " ms, CPU (NCC) after the GPU " + std::to_string(int(tail_ms)) + " ms";
}

void Session::register_cpu(const RegParams& p) {
    const int n = int(tiles_.size());
    std::vector<std::atomic<int>> refs(n);
    for (auto& r : refs) r = 0;
    for (auto& e : edges_) { refs[e.i]++; refs[e.j]++; }
    std::vector<std::shared_ptr<Spectrum>> spec(n);
    std::vector<std::once_flag> once(n);
    std::mutex sm;
    auto get = [&](int k) {
        std::call_once(once[k], [&] {
            auto s = std::make_shared<Spectrum>();
            tile_spectrum(*tiles_[k], *s);
            std::lock_guard<std::mutex> lk(sm);
            spec[k] = s;
        });
        std::lock_guard<std::mutex> lk(sm);
        return spec[k];
    };
    auto release = [&](int k) {
        if (--refs[k] == 0) {
            std::lock_guard<std::mutex> lk(sm);
            spec[k].reset();
        }
    };
    parallel_for(edges_.size(), [&](size_t k) {
        Edge& e = edges_[k];
        auto fa = get(e.i), fb = get(e.j);
        register_pair(*tiles_[e.i], *tiles_[e.j], *fa, *fb, e, p);
        fa.reset(); fb.reset();
        release(e.i);
        release(e.j);
    }, pool_.size());
    backend_used_ = "cpu";
}

std::vector<Vec2> Session::solve(const SolveParams& p, SolveStats* stats) {
    return solve_positions(predicted(), edges_, p, stats);
}

void Session::gain_tile(size_t i, const std::array<double, 9>& g) {
    Tile& t = *tiles_.at(i);
    if (!t.ready) return;
    const double hx = 0.5 * (t.w - 1), hy = 0.5 * (t.h - 1);
    for (int y = 0; y < t.h; ++y) {
        const double yn = (y - hy) / std::max(hy, 1.0);
        for (int x = 0; x < t.w; ++x) {
            const double xn = (x - hx) / std::max(hx, 1.0);
            uint8_t* p = &t.rgb[(size_t(y) * t.w + x) * 3];
            for (int c = 0; c < 3; ++c) {
                const double f = std::exp(g[3 * c] + g[3 * c + 1] * xn + g[3 * c + 2] * yn);
                p[c] = uint8_t(std::clamp(p[c] * f + 0.5, 0.0, 255.0));
            }
        }
    }
}

std::array<double, 2> Session::remove_fixed_pattern(int max_frames, double min_rel) {
    std::vector<Tile*> ts;
    for (auto& t : tiles_) if (t->ready && !t->failed) ts.push_back(t.get());
    if (ts.size() < 12) return {0.0, 0.0};
    const int w = ts[0]->w, h = ts[0]->h;
    for (auto* t : ts) if (t->w != w || t->h != h) return {0.0, 0.0};
    const size_t step = std::max<size_t>(1, ts.size() / size_t(std::max(12, max_frames)));
    std::vector<Tile*> use;
    for (size_t k = 0; k < ts.size(); k += step) use.push_back(ts[k]);
    const size_t n = size_t(w) * h, m = use.size();
    std::vector<int16_t> pat(n);
    parallel_for(size_t(h), [&](size_t y) {
        std::vector<int16_t> v(m);
        for (size_t x = 0; x < size_t(w); ++x) {
            const size_t i = y * w + x;
            for (size_t k = 0; k < m; ++k) v[k] = use[k]->reg[i];
            std::nth_element(v.begin(), v.begin() + m / 2, v.end());
            pat[i] = v[m / 2];
        }
    });
    double sp = 0, sf = 0;
    for (size_t i = 0; i < n; ++i) {
        sp += double(pat[i]) * pat[i];
        sf += double(use[0]->reg[i]) * use[0]->reg[i];
    }
    const double rel = sf > 0 ? std::sqrt(sp / sf) : 0.0;
    if (rel < min_rel) return {0.0, rel};
    for (auto* t : ts)
        for (size_t i = 0; i < n; ++i)
            t->reg[i] = int16_t(std::clamp(int(t->reg[i]) - int(pat[i]), -32767, 32767));
    return {double(m), rel};
}

}  // namespace ms
