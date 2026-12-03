"""The summary window after a stitch: what came out, what failed, the worst pairs and their frames, the peaks
(position and height), the best and worst filtered correlation windows, the crosses found, the uncertainty
map; the parameters can be changed.  Confirm: the map is the result.  Decline: the changed parameters are
remembered for the next scan of this objective.
"""
from __future__ import annotations

import numpy as np

EDITABLE = [("alpha", "whitening alpha"), ("k_lo", "band k_lo"), ("k_hi", "band k_hi"), ("min_psr", "min PSR"),
            ("min_rho", "min rho (ECC)"), ("cross_thr", "cross threshold"), ("overlap", "overlap"),
            ("average", "frames averaged"), ("target_um", "target, um")]


def show_summary(rep: dict, params, objective: str):
    try:
        import tkinter as tk
        from tkinter import ttk
    except Exception:
        return ("confirm" if rep["quality"]["ok"] else "decline"), {}
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from PIL import Image

    q = rep["quality"]
    root = tk.Tk()
    root.title(f"MStitch: summary ({objective}) -- {'OK' if q['ok'] else 'FAILED'}")
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)

    # --- overview
    f1 = ttk.Frame(nb); nb.add(f1, text="Map and crosses")
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ax[0].imshow(Image.open(rep["preview"])); ax[0].set_title(
        f"crosses: {rep['crosses']['used']} used (green), {rep['crosses']['held']} held out (blue), "
        f"{rep['crosses']['rejected']} rejected (red/orange); bad frames and pairs red", fontsize=8)
    ax[1].imshow(Image.open(rep["uncertainty"])); ax[1].set_title("uncertainty map", fontsize=9)
    for a in ax:
        a.axis("off")
    FigureCanvasTkAgg(fig, f1).get_tk_widget().pack(fill="both", expand=True)

    # --- pairs
    f2 = ttk.Frame(nb); nb.add(f2, text="Pairs and peaks")
    prs = rep["pairs"]
    fig2, ax2 = plt.subplots(1, 3, figsize=(13, 4.5))
    px = np.array([p["peak"][0] for p in prs if p["peak"]]); py = np.array([p["peak"][1] for p in prs if p["peak"]])
    psr = np.array([p["psr"] for p in prs if p["peak"]]); ok = np.array([p["ok"] for p in prs if p["peak"]])
    if len(px):
        sc_ = ax2[0].scatter(px, py, c=psr, s=12, cmap="viridis"); ax2[0].scatter(px[~ok], py[~ok], s=40, facecolors="none", edgecolors="r")
        fig2.colorbar(sc_, ax=ax2[0], label="PSR"); ax2[0].set_title("peak positions vs the stage's prediction (px)")
        ax2[1].hist(psr, 40); ax2[1].axvline(params.min_psr, c="r"); ax2[1].set_title("peak heights (PSR)")
        chi = np.array([p["chi"] for p in prs if p["chi"] is not None and np.isfinite(p["chi"])])
        ax2[2].hist(chi, 40); ax2[2].set_title("pair residual / its sigma")
    FigureCanvasTkAgg(fig2, f2).get_tk_widget().pack(fill="both", expand=True)
    tv = ttk.Treeview(f2, columns=("pair", "psr", "rho", "chi", "why"), show="headings", height=8)
    for c_ in ("pair", "psr", "rho", "chi", "why"):
        tv.heading(c_, text=c_)
    for p in sorted(prs, key=lambda p: (p["ok"], p["psr"]))[:30]:
        tv.insert("", "end", values=(f"{p['a']}-{p['b']}", f"{p['psr']:.0f}", f"{p['rho']:.3f}",
                                     f"{p['chi']:.2f}" if p["chi"] is not None else "", p["why"] or "ok"))
    tv.pack(fill="x")

    # --- filter windows
    f3 = ttk.Frame(nb); nb.add(f3, text="Filter windows")
    ws = rep.get("windows", {})
    allw = [("worst", w) for w in ws.get("worst", [])[:6]] + [("best", w) for w in ws.get("best", [])[:3]]
    if allw:
        fig3, ax3 = plt.subplots(1, len(allw), figsize=(2.2 * len(allw), 2.8))
        for a_, (kind, (fa, fb, ps, w)) in zip(np.atleast_1d(ax3), allw):
            a_.imshow(w, cmap="magma"); a_.set_title(f"{kind} {fa}-{fb}\nPSR {ps:.0f}", fontsize=8); a_.axis("off")
        FigureCanvasTkAgg(fig3, f3).get_tk_widget().pack(fill="both", expand=True)

    # --- numbers and parameters
    f4 = ttk.Frame(nb); nb.add(f4, text="Metrics and parameters")
    txt = tk.Text(f4, height=18, width=110)
    lines = [f"status: {rep['status'].upper()}", ""]
    for k, v in q.items():
        if k not in ("fails",):
            lines.append(f"{k:24s} {v}")
    lines += ["", "FAILS:" if q["fails"] else "all limits met"] + [f"  - {f}" for f in q["fails"]]
    if rep.get("bad_frames"):
        lines += ["", "frames still bad: " + ", ".join(f"{k} ({w})" for k, w in list(rep["bad_frames"].items())[:20])]
    txt.insert("1.0", "\n".join(lines))
    for i, l in enumerate(lines, 1):
        if l.startswith("  - ") or l.startswith("FAILS") or "FAILED" in l:
            txt.tag_add("bad", f"{i}.0", f"{i}.end")
    txt.tag_config("bad", foreground="red")
    txt.pack(fill="both")
    fr = ttk.Frame(f4); fr.pack(fill="x")
    entries = {}
    for n, (k, lab) in enumerate(EDITABLE):
        ttk.Label(fr, text=lab).grid(row=n // 3, column=2 * (n % 3), sticky="e")
        e = ttk.Entry(fr, width=10); e.insert(0, str(getattr(params, k))); e.grid(row=n // 3, column=2 * (n % 3) + 1)
        entries[k] = e

    out = {"decision": "decline"}

    def finish(dec):
        out["decision"] = dec
        out["changed"] = {}
        for k, e in entries.items():
            try:
                v = type(getattr(params, k))(e.get())
            except ValueError:
                continue
            if v != getattr(params, k):
                out["changed"][k] = v
        root.destroy()

    bf = ttk.Frame(root); bf.pack(fill="x")
    cb = ttk.Button(bf, text="Confirm", command=lambda: finish("confirm"))
    cb.pack(side="right", padx=8, pady=6)
    if not q["ok"]:
        cb.state(["disabled"])                     # a failed stitch cannot be confirmed as a result
    ttk.Button(bf, text="Decline (rescan with these parameters)", command=lambda: finish("decline")).pack(side="right")
    root.mainloop()
    plt.close("all")
    return out["decision"], out.get("changed", {})
