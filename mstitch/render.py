"""The map and what goes with it.

out/
  manifest.json   size, um_per_px, origin, stage_from_px, lattice_from_px, tiles, quality, status
  tiles/*.png     RGBA 2048 x 2048, every map pixel from the frame whose centre is nearest (no ghosting)
  crosses.csv     every cross: map px, drawing um (relative to the lattice), node, residual, status
  poses.csv       every frame: stage reading, solved position, sigma, taken again or not
  preview.png     the map, smaller, crosses marked (green used, blue held out, red rejected), bad frames red
  uncertainty.png sigma of every frame's position
  report.json     all numbers
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .backend import asnp, asxp, ndi, xp
from .optics import frame_geom


def _footprint(X, B, W, H):
    c, _ = frame_geom(W, H)
    corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float) - c
    return X[:, None, :] + corners @ B.T


def frame_gains(sc, P, ids, drawn) -> dict:
    """one brightness factor per frame so that overlaps agree (log g_a + log m_a = log g_b + log m_b, mean of
    log g = 0): removes the exposure / lamp / leftover vignetting steps between frames.  Only brightness: no
    pixel moves, so the geometry (and the lithography) is untouched."""
    from .register import _crops
    rows, rhs = [], []
    loc = {n: i for i, n in enumerate([n for n in range(len(ids)) if ids[n] in drawn])}
    for pr in P.pairs:
        if not pr.ok or pr.a not in loc or pr.b not in loc:
            continue
        ga, gb = sc.store.grey(ids[pr.a]), sc.store.grey(ids[pr.b])
        si = np.round(pr.s)
        h = min(ga.shape[0] - abs(int(si[1])), ga.shape[0]) - 8
        w = min(ga.shape[1] - abs(int(si[0])), ga.shape[1]) - 8
        if h < 32 or w < 32:
            continue
        a, b, _ = _crops(ga, gb, si, (h, w))
        ma, mb = float(np.median(a)), float(np.median(b))
        if ma <= 1 or mb <= 1:
            continue
        r = np.zeros(len(loc)); r[loc[pr.a]] = 1; r[loc[pr.b]] = -1
        rows.append(r); rhs.append(np.log(mb) - np.log(ma))
    if not rows:
        return {}
    rows.append(np.ones(len(loc)) * 10); rhs.append(0.0)
    lg = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    inv = {i: n for n, i in loc.items()}
    return {inv[i]: float(np.exp(v)) for i, v in enumerate(lg)}


def inner_rectangle(fp4, A, c, W, H, lo, um_px, size, step=8):
    """the largest axis-aligned rectangle of the map covered by frames everywhere: the edge (row or column) with
    the least coverage is cut until every edge is fully covered.  Returns (x0, y0, x1, y1) in map px."""
    ny, nx = size[1] // step + 1, size[0] // step + 1
    yy, xx = np.mgrid[0:ny, 0:nx] * step
    wx, wy = lo[0] + um_px * xx, lo[1] + um_px * yy
    cov = np.zeros((ny, nx), bool)
    for Xn in fp4:
        qx = A[0, 0] * (wx - Xn[0]) + A[0, 1] * (wy - Xn[1]) + c[0]
        qy = A[1, 0] * (wx - Xn[0]) + A[1, 1] * (wy - Xn[1]) + c[1]
        cov |= (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
    y0, y1, x0, x1 = 0, ny, 0, nx
    while y1 - y0 > 2 and x1 - x0 > 2:
        edges = {"top": cov[y0, x0:x1].mean(), "bottom": cov[y1 - 1, x0:x1].mean(),
                 "left": cov[y0:y1, x0].mean(), "right": cov[y0:y1, x1 - 1].mean()}
        e = min(edges, key=edges.get)
        if edges[e] >= 1.0:
            break
        if e == "top": y0 += 1
        elif e == "bottom": y1 -= 1
        elif e == "left": x0 += 1
        else: x1 -= 1
    return x0 * step, y0 * step, (x1 - 1) * step, (y1 - 1) * step


def render_all(sc, P, sol, q, ids, tile=2048, preview_max=3000, draw=None, k=1) -> dict:
    """draw: the frames (global ids) the map is made of (default all); k: map pixel = k half-size pixels (big
    scans: colour thumbnails shrunk k times, the map within its size budget)"""
    out = Path(sc.out)
    status = "ok" if q["ok"] else "failed"
    folder = out if q["ok"] else out / "FAILED_preview"
    (folder / "tiles").mkdir(parents=True, exist_ok=True)
    W, H = P.W, P.H
    c, _ = frame_geom(W, H)
    B = sol.B
    A = np.linalg.inv(B)
    um_px = float(np.sqrt(abs(np.linalg.det(B)))) * k
    drawn = set(ids if draw is None else draw)
    fp = _footprint(sol.X, B, W, H).reshape(-1, 2)
    lo, hi = fp.min(0), fp.max(0)
    size = np.ceil((hi - lo) / um_px).astype(int) + 1
    origin = lo
    p = sc.p
    if getattr(p, "crop", True):
        # the map as one rectangle: the stepped edges (frames sticking out) cut off
        A_ = np.linalg.inv(B) * 1.0
        x0r, y0r, x1r, y1r = inner_rectangle(sol.X[[n for n in range(len(ids)) if ids[n] in drawn]], A_, c, W, H,
                                             lo, um_px, size)
        origin = lo + um_px * np.array([x0r, y0r])
        size = np.array([x1r - x0r + 1, y1r - y0r + 1])
    colour = sc.colour
    # grey scaling from a sample of frames
    dl = [i for i in ids if i in drawn]
    smp = np.concatenate([sc.store.grey(i)[::8, ::8].ravel() for i in dl[:: max(1, len(dl) // 20)]])
    g_lo, g_hi = np.percentile(smp, [0.5, 99.5])

    blend = getattr(sc.p, "blend", True)
    gains = frame_gains(sc, P, ids, drawn) if blend else {}
    band_px = 40.0                                     # width of the soft seam, map px

    def frame_img(fid):
        """image and its pixel size in half px"""
        if colour:
            r = sc.store.rgb(fid)
            if r is not None:
                return r.astype(np.float32), (W / r.shape[1])
        g = (sc.store.grey(fid) - g_lo) / (g_hi - g_lo) * 255
        if k > 1:
            h, w = g.shape[0] // k * k, g.shape[1] // k * k
            g = g[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))
        return np.repeat(g[..., None], 3, -1), float(k)

    X = sol.X
    names = []
    small = max(1, int(np.ceil(max(size) / preview_max)))
    prev = np.zeros((size[1] // small + 1, size[0] // small + 1, 3), np.uint8)
    for ty, y0 in enumerate(range(0, size[1], tile)):
        for tx, x0 in enumerate(range(0, size[0], tile)):
            w, h = min(tile, size[0] - x0), min(tile, size[1] - y0)
            t_lo = origin + um_px * np.array([x0, y0])
            t_hi = origin + um_px * np.array([x0 + w, y0 + h])
            ff = np.array([n for n in range(len(ids)) if ids[n] in drawn
                           and (fp[4 * n:4 * n + 4].max(0) >= t_lo).all() and (fp[4 * n:4 * n + 4].min(0) <= t_hi).all()])
            if not len(ff):
                continue
            best = xp.full((h, w), 1e30, xp.float32)
            own = xp.full((h, w), -1, xp.int32)
            img = xp.zeros((h, w, 3), xp.float32)
            geo = []
            # every frame only over its own footprint in this tile (not the whole tile): the work is the frames'
            # area, whatever the tile size
            for n in ff:
                fu = (fp[4 * n:4 * n + 4] - t_lo) / um_px
                u0, v0 = np.floor(fu.min(0)).astype(int) - 1
                u1, v1 = np.ceil(fu.max(0)).astype(int) + 2
                u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, w), min(v1, h)
                if u1 <= u0 or v1 <= v0:
                    continue
                sl = (slice(v0, v1), slice(u0, u1))
                vv, uu = xp.mgrid[v0:v1, u0:u1].astype(xp.float32)
                wx = float(t_lo[0]) + um_px * uu
                wy = float(t_lo[1]) + um_px * vv
                qx = A[0, 0] * (wx - X[n, 0]) + A[0, 1] * (wy - X[n, 1]) + c[0]
                qy = A[1, 0] * (wx - X[n, 0]) + A[1, 1] * (wy - X[n, 1]) + c[1]
                inside = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
                if not bool(inside.any()):
                    continue
                d = xp.sqrt((wx - X[n, 0]) ** 2 + (wy - X[n, 1]) ** 2) / um_px      # map px from the frame's centre
                sel = inside & (d < best[sl])
                best[sl] = xp.where(sel, d, best[sl])
                own[sl] = xp.where(sel, n, own[sl])
                geo.append((n, sl, qx, qy, inside, d))
            if blend:
                # soft seams: every frame that covers a pixel weighs exp(-(d - d_nearest) / band), times a taper to 0
                # at its own border (no step where a frame ends); every frame placed by the same solve, so the
                # mixed pixels are the same point of the sample (< 0.2 px apart): nothing doubles, nothing moves
                num = xp.zeros((h, w, 3), xp.float32)
                den = xp.zeros((h, w), xp.float32)
                for (n, sl, qx, qy, inside, d) in geo:
                    edge = xp.minimum(xp.minimum(qx, W - 1 - qx), xp.minimum(qy, H - 1 - qy)) / k
                    bs = best[sl]
                    # (where this frame is not, best may be "none yet": the difference clipped, no overflow)
                    wgt = xp.exp(-xp.clip(d - bs, 0, 4 * band_px) / (band_px / 3)) * xp.clip(edge / band_px, 0, 1) * inside
                    wgt = xp.where(d - bs > band_px, 0, wgt)
                    if not bool((wgt > 0).any()):
                        continue
                    fimg, kk = frame_img(ids[n])
                    fi = asxp(fimg) * gains.get(n, 1.0)
                    ty_, tx_ = (qy - (kk - 1) / 2) / kk, (qx - (kk - 1) / 2) / kk
                    crd = xp.stack([ty_, tx_])
                    for ch in range(3):
                        num[sl + (ch,)] += wgt * ndi.map_coordinates(fi[..., ch], crd, order=1, mode="nearest")
                    den[sl] += wgt
                img = xp.where(den[..., None] > 0, num / xp.maximum(den, 1e-12)[..., None], 0)
                own = xp.where(den > 0, own, -1)
            else:
                for (n, sl, qx, qy, inside, d) in geo:
                    sel = own[sl] == n
                    if not bool(sel.any()):
                        continue
                    fimg, kk = frame_img(ids[n])
                    fi = asxp(fimg)
                    ty_, tx_ = (qy - (kk - 1) / 2) / kk, (qx - (kk - 1) / 2) / kk     # into the (shrunk) image
                    crd = xp.stack([ty_, tx_])
                    for ch in range(3):
                        v = ndi.map_coordinates(fi[..., ch], crd, order=1, mode="nearest")
                        img[sl + (ch,)] = xp.where(sel, v, img[sl + (ch,)])
            rgba = xp.concatenate([xp.clip(img, 0, 255), xp.where(own >= 0, 255, 0)[..., None].astype(xp.float32)], -1)
            rgba = asnp(rgba).astype(np.uint8)
            name = f"tiles/{ty}_{tx}.png"
            Image.fromarray(rgba, "RGBA").save(folder / name)
            names.append({"file": name, "x": x0, "y": y0})
            sm = rgba[::small, ::small, :3]
            prev[y0 // small:y0 // small + sm.shape[0], x0 // small:x0 // small + sm.shape[1]] = sm
    # ---- crosses and frames
    S_inv = np.linalg.inv(sol.S)
    to_px = lambda wpt: (np.asarray(wpt) - origin) / um_px
    crows = []
    for cr in P.crosses:
        wpt = sol.X[cr.frame] + B @ (cr.q - c)
        st = ("held out" if cr.hold else "used") if (cr.idx is not None and cr.use) else (
            "outlier" if cr.idx is not None else "not a cross")
        u, v = to_px(wpt)
        crows.append(dict(u=round(u, 3), v=round(v, 3), x_um=round(wpt[0] - sol.O[0], 4), y_um=round(wpt[1] - sol.O[1], 4),
                          i=cr.idx[0] if cr.idx else "", j=cr.idx[1] if cr.idx else "",
                          resid_um=round(float(np.hypot(*cr.resid)), 4) if cr.resid is not None and cr.idx else "",
                          sigma_px=round(2 * cr.sigma, 4), frame=ids[cr.frame], status=st, flags=cr.flags.strip()))
    _csv(folder / "crosses.csv", crows)
    bad = sc.bad_frames(P, sol, ids)
    prow = []
    for n, k in enumerate(ids):
        m = sc.store.meta[k]
        prow.append(dict(id=k, tag=m["tag"], row=m["row"], col=m["col"], x_um=m["stage"][0], y_um=m["stage"][1],
                         X_um=round(sol.X[n, 0], 4), Y_um=round(sol.X[n, 1], 4),
                         sigma_um=round(float(sol.sigma_X[n]), 4) if sol.sigma_X is not None else "",
                         sharp=round(m["sharp"], 3), bad=bad.get(n, "")))
    _csv(folder / "poses.csv", prow)
    # preview with marks
    im = Image.fromarray(prev)
    dr = ImageDraw.Draw(im)
    col = {"used": (0, 220, 0), "held out": (40, 120, 255), "outlier": (255, 0, 0), "not a cross": (255, 160, 0)}
    for r in crows:
        x, y = r["u"] / small, r["v"] / small
        dr.ellipse([x - 3, y - 3, x + 3, y + 3], outline=col[r["status"]], width=2)
    fpk = _footprint(sol.X, B, W, H)
    for n in bad:
        pts = [tuple(to_px(fpk[n, i]) / small) for i in (0, 1, 3, 2, 0)]
        dr.line(pts, fill=(255, 0, 0), width=3)
    for pr in P.pairs:
        if not pr.ok:
            a, b = to_px(sol.X[pr.a]) / small, to_px(sol.X[pr.b]) / small
            dr.line([tuple(a), tuple(b)], fill=(255, 0, 0), width=2)
    im.save(folder / "preview.png")
    # uncertainty map
    unc = np.zeros(prev.shape[:2], np.float32)
    if sol.sigma_X is not None:
        for n in range(len(ids)):
            u0, v0 = (fpk[n].min(0) - origin) / um_px / small
            u1, v1 = (fpk[n].max(0) - origin) / um_px / small
            unc[int(v0):int(v1), int(u0):int(u1)] = np.maximum(unc[int(v0):int(v1), int(u0):int(u1)], sol.sigma_X[n])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8 * unc.shape[0] / max(unc.shape[1], 1) + 0.6))
    hm = ax.imshow(np.where(unc > 0, unc * 1000, np.nan), cmap="magma_r")
    ax.set_title("position uncertainty of the frames, nm"); ax.axis("off")
    fig.colorbar(hm, ax=ax, fraction=0.03)
    fig.savefig(folder / "uncertainty.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    # manifest
    stage_from_px = np.column_stack([S_inv * um_px, S_inv @ (origin - sol.t0)])
    man = dict(size=[int(size[0]), int(size[1])], level=2, origin=origin.tolist(), um_per_px=um_px,
               stage_from_px=stage_from_px.tolist(),
               lattice_from_px=[[um_px, 0, float(origin[0] - sol.O[0])], [0, um_px, float(origin[1] - sol.O[1])]],
               lattice=sc.lattice, tile=tile, tiles=names, quality=q, status=status, objective=sc.obj,
               blend=bool(blend), cropped=bool(getattr(sc.p, "crop", True)),
               mstitch="2.0.0")
    (folder / "manifest.json").write_text(json.dumps(man, indent=1, default=_js), encoding="utf-8")
    worst = sorted([pr for pr in P.pairs if pr.s is not None], key=lambda p: (p.ok, p.psr))[:8]
    best = sorted([pr for pr in P.pairs if pr.ok], key=lambda p: -p.psr)[:3]
    report = dict(status=status, quality=q, out=str(folder), preview=str(folder / "preview.png"),
                  uncertainty=str(folder / "uncertainty.png"), n_frames=len(ids),
                  crosses=dict(used=sum(r["status"] == "used" for r in crows), held=sum(r["status"] == "held out" for r in crows),
                               rejected=sum(r["status"] in ("outlier", "not a cross") for r in crows)),
                  pairs=[dict(a=ids[pr.a], b=ids[pr.b], psr=pr.psr, rho=pr.rho, ok=pr.ok, why=pr.why,
                              peak=list(pr.peak), chi=float(sol.pair_chi[k]) if sol.pair_chi is not None else None)
                         for k, pr in enumerate(P.pairs)],
                  bad_frames={int(ids[n]): w for n, w in bad.items()},
                  log=sc.log[-200:])
    (folder / "report.json").write_text(json.dumps(report, indent=1, default=_js), encoding="utf-8")
    report["windows"] = dict(worst=[(ids[p.a], ids[p.b], p.psr, p.window) for p in worst if p.window is not None],
                             best=[(ids[p.a], ids[p.b], p.psr, p.window) for p in best if p.window is not None])
    return report


def _csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
