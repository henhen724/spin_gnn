#!/usr/bin/env python3
"""Figures for the stage OP deck, from OP_traj_r69-r70-r71.csv only.

Every panel is one claim. Curves are labelled at their right-hand end with
label_line and there is no legend box; no panel carries two y-axes.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/home/users/hshunt/.local/lib/claude-slides")
from slides import SERIES, MUTED, style_axes, label_line      # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.stageop_fit import load, per_run, t_star, T_MAX, IN   # noqa: E402

OUT = "/home/users/hshunt/slides/decks/spin-gnn/iterated-map/figures"
DPI = 150


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote %s" % p)


def main():
    runs = load(IN)
    ids = sorted(runs)
    M = {i: per_run(runs[i]) for i in ids}
    lab = {i: "seed %d" % runs[i]["seed"] for i in ids}
    tt = np.arange(T_MAX)

    # ---- 1. delta_t: U-shaped, biggest at the end ----------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, i in enumerate(ids):
        y = M[i]["delta"][:T_MAX]
        ax.plot(tt, y, color=SERIES[k], lw=2, rasterized=True)
        label_line(ax, tt[-1], y[-1], lab[i], color=SERIES[k],
                   dy=(0, 7, -7)[k])
        j = int(np.argmin(y))
        ax.plot([j], [y[j]], "o", color=SERIES[k], ms=5)
        print("%s  delta min %.5f at t=%d   delta_0 %.5f   delta_15 %.5f"
              % (lab[i], y[j], j, y[0], y[15]))
    ax.set_xlim(-0.4, 17.6)
    style_axes(ax, xlabel="iteration $t$",
               ylabel=r"$\delta_t=\|h_{t+1}-h_t\|/\|h_t\|$")
    save(fig, "delta.png")

    # ---- 2. effective rank: expands, then collapses --------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, i in enumerate(ids):
        y = M[i]["eff_rank"].mean(axis=0)
        ax.plot(np.arange(T_MAX + 1), y, color=SERIES[k], lw=2, rasterized=True)
        j = int(np.argmax(y))
        # the three curves all land on 2-4 at t=16, so label at the peak,
        # where they are furthest apart, not at the right-hand end
        label_line(ax, j, y[j], lab[i], color=SERIES[k], dx=-14, dy=10)
        print("%s  eff_rank peak %.2f at t=%d   t=1 %.2f   t=16 %.2f"
              % (lab[i], y[j], j, y[1], y[16]))
    ax.set_xlim(-0.4, 16.6)
    ax.set_ylim(0, 78)
    ax.set_xticks(range(0, 17, 2))
    style_axes(ax, xlabel="iteration $t$",
               ylabel="effective rank of $h_t$  (out of 320)")
    save(fig, "effrank.png")

    # ---- 3. logit lens, colour arm -------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, i in enumerate(ids):
        y = M[i]["acc_color"]
        ax.plot(np.arange(T_MAX + 1), y, color=SERIES[k], lw=2, rasterized=True)
        ts = t_star(y)
        # all three saturate at 1.0, so the labels are stacked by hand
        label_line(ax, T_MAX, y[-1], "%s, $t^{*}=%d$" % (lab[i], ts),
                   color=SERIES[k], dy=(2, -16, -34)[k])
        ax.plot([ts], [y[ts]], "o", color=SERIES[k], ms=6)
    ax.axhline(0.25, color=MUTED, lw=1, ls=":")
    ax.text(16.3, 0.17, "chance, $q=4$", color=MUTED, fontsize=9, ha="right")
    ax.set_xlim(-0.4, 22.0)
    ax.set_ylim(0, 1.09)
    ax.set_xticks(range(0, 17, 2))
    style_axes(ax, xlabel="iteration $t$",
               ylabel="colour accuracy of $\\mathrm{readout}(\\mathrm{norm}(h_t))$")
    save(fig, "lens_color.png")

    # ---- 4. the two arms, one panel per seed ---------------------------
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for k, i in enumerate(ids):
        ax = axs[k]
        x = np.arange(T_MAX + 1)
        ax.plot(x, M[i]["acc_color"], color=SERIES[0], lw=2, rasterized=True)
        ax.plot(x, M[i]["acc_node"], color=SERIES[1], lw=2, rasterized=True)
        ax.set_xlim(-0.4, 16.4)
        ax.set_ylim(0, 1.06)
        ax.set_title(lab[i], fontsize=11, color=MUTED)
        style_axes(ax, xlabel="iteration $t$",
                   ylabel="accuracy" if k == 0 else None)
        if k == len(ids) - 1:
            label_line(ax, 16, M[i]["acc_color"][16], "colour", color=SERIES[0])
            label_line(ax, 16, M[i]["acc_node"][16], "node", color=SERIES[1])
        print("%s  node arm t=11 %.4f  t=16 %.4f   colour t=11 %.4f  t=16 %.4f"
              % (lab[i], M[i]["acc_node"][11], M[i]["acc_node"][16],
                 M[i]["acc_color"][11], M[i]["acc_color"][16]))
    fig.subplots_adjust(right=0.88)
    save(fig, "lens_arms.png")

    # ---- 5. direction of successive updates ----------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, i in enumerate(ids):
        y = M[i]["cos"][1:T_MAX]
        ax.plot(np.arange(1, T_MAX), y, color=SERIES[k], lw=2, rasterized=True)
        label_line(ax, T_MAX - 1, y[-1], lab[i], color=SERIES[k])
        print("%s  cos min %.5f at t=%d" % (lab[i], y.min(), 1 + int(np.argmin(y))))
    ax.axhline(0.0, color=MUTED, lw=1, ls=":")
    ax.set_xlim(0.6, 17.4)
    ax.set_ylim(0, 1.02)
    style_axes(ax, xlabel="iteration $t$",
               ylabel=r"$\cos(h_{t+1}-h_t,\; h_t-h_{t-1})$")
    save(fig, "cos.png")

    # ---- 6. does the answer appear later on harder puzzles? ------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, i in enumerate(ids):
        rhos = sorted(runs[i]["bins"], reverse=True)
        ys = []
        for rho in rhos:
            rows = runs[i]["bins"][rho]["rows"]
            acc = np.array([float(rows[t]["n_color_ok"])
                            / max(float(rows[t]["n_color"]), 1.0)
                            for t in range(T_MAX + 1)])
            ys.append(t_star(acc))
        ax.plot(rhos, ys, color=SERIES[k], lw=2, marker="o", ms=4,
                rasterized=True)
        label_line(ax, rhos[-1], ys[-1], lab[i], color=SERIES[k], dx=10)
        print("%s  t* by rho (0.95 -> 0.33): %s" % (lab[i], ys))
    ax.set_xlim(0.99, 0.29)
    ax.set_ylim(9.5, 13.5)
    ax.set_yticks([10, 11, 12, 13])
    style_axes(ax, xlabel=r"hint density $\rho$",
               ylabel="$t^{*}$, first iteration at 95% of final accuracy")
    save(fig, "tstar_by_density.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
