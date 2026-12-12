#!/usr/bin/env python3
"""Stage OP: adjudicate S1-S5 and D1-D6 from OP_traj_r69-r70-r71.csv.

Written AFTER the job landed, from the numbers it printed. RULE8's lesson is
that a pre-written `reading()` will assert the opposite of the measurement and
quote the contradicting number in the same sentence, so nothing here states a
conclusion -- it prints the quantities and the bar, and VERDICT.txt is written
by hand from what this prints.

POOLING. delta_rel and cos_prev are ratios of sums, so pooling them over the
14 densities is exact and is done on the sums, never on the ratios:

    sq_h[t] = n_valid[t] * rms_h[t]**2                 (rms_h is per token)
    sq_d[t] = delta_rel[t]**2 * sq_h[t]
    dot[t]  = cos_prev[t] * sqrt(sq_d[t] * sq_d[t-1])

    delta_pooled[t] = sqrt(sum sq_d[t] / sum sq_h[t])
    cos_pooled[t]   = sum dot[t] / sqrt(sum sq_d[t] * sum sq_d[t-1])

The accuracy arms are counts and pool by summing. eff_rank does NOT pool: a
participation ratio of a pooled covariance is not the average of the per-bin
ratios, so it is reported as a mean over the 14 bins with its range, and said
to be that.
"""

import csv
import os
import sys

import numpy as np

IN = os.environ.get(
    "OP_CSV",
    "/scratch/users/hshunt/spin_gnn/runs/stageop_2026-12-07/OP_traj_r69-r70-r71.csv")
T_MAX = 16                 # h_0 .. h_16, so delta is defined for t = 0..15
EXPECT_PARAMS = 613818
EXPECT_BINS = 14
EXPECT_N = 400
D1_BAR = 1e-5
S1_BAR = -0.90
S2_BAR = 0.01
S3_BAR = 12
S4_BAR = 2.0
LENS_FRAC = 0.95           # t* = smallest t with acc >= 0.95 * acc(t=16)


def spearman(x, y):
    def rank(v):
        o = np.argsort(np.asarray(v, float), kind="mergesort")
        r = np.empty(len(v), float)
        r[o] = np.arange(len(v), dtype=float)
        # average ties
        v = np.asarray(v, float)[o]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[j + 1] == v[i]:
                j += 1
            if j > i:
                r[o[i:j + 1]] = np.mean(r[o[i:j + 1]])
            i = j + 1
        return r
    a, b = rank(x), rank(y)
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def load(path):
    runs = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            r = runs.setdefault(row["run_id"], dict(
                seed=int(row["seed"]), cell=row["cell"],
                params=int(row["n_trainable_params"]),
                val_acc=float(row["val_acc"]), bins={}, d1=0.0))
            r["d1"] = max(r["d1"], float(row["d1_resid"]))
            b = r["bins"].setdefault(float(row["rho"]), dict(
                md5=row["inst_md5"], n_inst=int(row["n_instances"]),
                n_scored=int(row["n_scored"]), n_skipped=int(row["n_skipped"]),
                rows={}))
            b["rows"][int(row["t"])] = row
    return runs


def per_run(r):
    """Exact pooled delta / cos / accuracies, and the eff_rank spread."""
    T = T_MAX + 1
    sq_h, sq_d, dot = np.zeros(T), np.zeros(T), np.zeros(T)
    n_color = np.zeros(T)
    n_color_ok = np.zeros(T)
    n_node = np.zeros(T)
    n_node_inF = np.zeros(T)
    er = np.zeros((EXPECT_BINS, T))
    for bi, rho in enumerate(sorted(r["bins"], reverse=True)):
        rows = r["bins"][rho]["rows"]
        for t in range(T):
            d = rows[t]
            nv = float(d["n_valid"])
            h2 = nv * float(d["rms_h"]) ** 2
            sq_h[t] += h2
            er[bi, t] = float(d["eff_rank"])
            n_color[t] += float(d["n_color"])
            n_color_ok[t] += float(d["n_color_ok"])
            n_node[t] += float(d["n_node"])
            n_node_inF[t] += float(d["n_node_inF"])
            if t < T_MAX:
                sq_d[t] += float(d["delta_rel"]) ** 2 * h2
        for t in range(1, T_MAX):
            d = rows[t]
            a = float(rows[t]["delta_rel"]) ** 2 * \
                float(rows[t]["n_valid"]) * float(rows[t]["rms_h"]) ** 2
            p = float(rows[t - 1]["delta_rel"]) ** 2 * \
                float(rows[t - 1]["n_valid"]) * float(rows[t - 1]["rms_h"]) ** 2
            dot[t] += float(d["cos_prev"]) * np.sqrt(a * p)
    delta = np.full(T, np.nan)
    delta[:T_MAX] = np.sqrt(sq_d[:T_MAX] / sq_h[:T_MAX])
    cos = np.full(T, np.nan)
    for t in range(1, T_MAX):
        cos[t] = dot[t] / np.sqrt(sq_d[t] * sq_d[t - 1])
    return dict(delta=delta, cos=cos, eff_rank=er,
                acc_color=n_color_ok / np.maximum(n_color, 1),
                acc_node=n_node_inF / np.maximum(n_node, 1),
                n_color=n_color, n_node=n_node, sq_h=sq_h, sq_d=sq_d)


def t_star(acc):
    tgt = LENS_FRAC * acc[T_MAX]
    for t in range(T_MAX + 1):
        if acc[t] >= tgt:
            return t
    return None


def main():
    runs = load(IN)
    ids = sorted(runs)
    print("stage OP fit -- %s" % os.path.basename(IN))
    print("runs %s  (seeds %s)"
          % (",".join(ids), ",".join(str(runs[i]["seed"]) for i in ids)))

    M = {i: per_run(runs[i]) for i in ids}

    # ---------------------------------------------------------------- D
    print("\n================ DIAGNOSTICS ================")
    d1 = max(runs[i]["d1"] for i in ids)
    print("D1  max |z_16 - model(x)| over every scored batch = %.3e  (bar %.0e)"
          "  %s" % (d1, D1_BAR, "PASS" if d1 < D1_BAR else "FAIL"))

    bad = [i for i in ids if runs[i]["params"] != EXPECT_PARAMS]
    print("D2  n_trainable_params == %d on all %d runs: %s"
          % (EXPECT_PARAMS, len(ids), "PASS" if not bad else "FAIL %s" % bad))
    print("    n_blocks == 1 and len(encoder.layers) == 1 were read from the")
    print("    loaded module by the pre-scorer and printed in the job log;")
    print("    they are not columns in this CSV.")

    print("D3  tiedness is demonstrated by n_blocks == 1 with exactly one")
    print("    encoder layer, so `encoder.layers[t %% 1]` IS the same object at")
    print("    all 16 iterations and id()/data_ptr() cannot differ. The job log")
    print("    prints the in_proj_weight pointer per run; two runs sharing a")
    print("    pointer there is the allocator reusing freed memory after")
    print("    `del model`, not a tie between runs, and nothing is read from it.")

    nb = sorted({len(runs[i]["bins"]) for i in ids})
    ni = sorted({b["n_inst"] for i in ids for b in runs[i]["bins"].values()})
    ns = sorted({b["n_skipped"] for i in ids for b in runs[i]["bins"].values()})
    print("D4a bins per run %s (want [%d]); n_instances %s (want [%d]); "
          "n_skipped %s  %s"
          % (nb, EXPECT_BINS, ni, EXPECT_N, ns,
             "PASS" if nb == [EXPECT_BINS] and ni == [EXPECT_N] else "FAIL"))
    same = all(len({runs[i]["bins"][rho]["md5"] for i in ids}) == 1
               for rho in runs[ids[0]]["bins"])
    print("D4b md5 identical across the three runs at every density: %s"
          % ("PASS" if same else "FAIL"))
    print("D4c NOT VERIFIABLE AS REGISTERED. D4 asked the 14 md5s to match")
    print("    'what stage SIB read', but no earlier stage recorded an md5 --")
    print("    `grep -rl inst_md5 scripts/ runs/` hits only stage OP. The bar")
    print("    is not moved: what CAN be established is printed instead (the")
    print("    files' mtime is 2026-11-17, before stage SIB ran on 2026-11-24,")
    print("    and the same `instance_cache` call built both reads).")
    for rho in sorted(runs[ids[0]]["bins"], reverse=True):
        print("      rho=%.2f  %s" % (rho, runs[ids[0]]["bins"][rho]["md5"]))

    print("D5  0 config keys differ outside {seed, baseline_accuracy,")
    print("    solve_metrics} -- pre-scorer, printed in the job log.")
    print("D6  D6a 0 integer counts moved under +37 padding; D6b worst")
    print("    relative change on the float arms 0.000e+00 (bar 1e-6) --")
    print("    pre-scorer, printed in the job log.")

    # ---------------------------------------------------------------- curves
    print("\n================ THE TRAJECTORY, POOLED OVER THE 14 DENSITIES "
          "================")
    print("delta_t = ||h_{t+1}-h_t|| / ||h_t||   (exact pooled ratio of sums)")
    hdr = "  t  " + "".join("   %-11s" % ("%s s%d" % (i, runs[i]["seed"]))
                            for i in ids)
    print(hdr)
    for t in range(T_MAX):
        print("  %2d " % t
              + "".join("   %-11.5f" % M[i]["delta"][t] for i in ids))

    print("\ncos(h_{t+1}-h_t, h_t-h_{t-1})   (exact pooled)")
    print(hdr)
    for t in range(1, T_MAX):
        print("  %2d " % t + "".join("   %-11.5f" % M[i]["cos"][t] for i in ids))

    print("\neffective rank out of %d -- mean over the 14 bins [min, max]" % 320)
    print("  t  " + "".join("   %-22s" % ("%s s%d" % (i, runs[i]["seed"]))
                            for i in ids))
    for t in range(T_MAX + 1):
        cells = []
        for i in ids:
            e = M[i]["eff_rank"][:, t]
            cells.append("   %6.2f [%5.2f,%6.2f]" % (e.mean(), e.min(), e.max()))
        print("  %2d " % t + "".join(cells))

    print("\nlogit lens, pooled over the 14 densities")
    print("  t  " + "".join("   %-23s" % ("%s s%d  color / node"
                                          % (i, runs[i]["seed"])) for i in ids))
    for t in range(T_MAX + 1):
        print("  %2d " % t + "".join("   %-23s"
                                     % ("%.4f / %.4f"
                                        % (M[i]["acc_color"][t],
                                           M[i]["acc_node"][t])) for i in ids))
    print("  populations: colour positions %s, node positions %s per run"
          % (sorted({int(M[i]["n_color"][0]) for i in ids}),
             sorted({int(M[i]["n_node"][0]) for i in ids})))

    # ---------------------------------------------------------------- S
    print("\n================ PREDICTIONS ================")

    print("S1  Spearman(delta_t, t) over t = 1..15, bar <= %.2f" % S1_BAR)
    s1 = {}
    for i in ids:
        tt = np.arange(1, T_MAX)
        s1[i] = spearman(tt, M[i]["delta"][1:T_MAX])
        print("      %s s%d  rho_S = %+.4f  %s"
              % (i, runs[i]["seed"], s1[i],
                 "<= bar" if s1[i] <= S1_BAR else "> bar"))
    hit1 = all(v <= S1_BAR for v in s1.values())
    print("    S1 %s  (M5 scores the seeds separately, so S1 hits only if all "
          "three do)" % ("HIT" if hit1 else "MISS"))

    print("S2  delta_15 >= %.2f" % S2_BAR)
    hit2 = True
    for i in ids:
        v = M[i]["delta"][15]
        hit2 &= v >= S2_BAR
        print("      %s s%d  delta_15 = %.5f  = %.0fx the bar"
              % (i, runs[i]["seed"], v, v / S2_BAR))
    print("    S2 %s" % ("HIT" if hit2 else "MISS"))

    print("S3  t* <= %d on all three seeds (t* = smallest t with lens accuracy"
          " >= %.0f%% of t=16)" % (S3_BAR, 100 * LENS_FRAC))
    hit3 = True
    for i in ids:
        tc, tn = t_star(M[i]["acc_color"]), t_star(M[i]["acc_node"])
        hit3 &= tc is not None and tc <= S3_BAR
        print("      %s s%d  t*(colour, the registered arm) = %s   "
              "t*(node) = %s   acc_color(16) = %.4f"
              % (i, runs[i]["seed"], tc, tn, M[i]["acc_color"][T_MAX]))
    print("    S3 %s" % ("HIT" if hit3 else "MISS"))

    print("S4  max_i delta_t / min_j delta_t <= %.1f at EVERY t" % S4_BAR)
    worst, wt = 0.0, -1
    for t in range(T_MAX):
        v = [M[i]["delta"][t] for i in ids]
        r = max(v) / min(v)
        if r > worst:
            worst, wt = r, t
        flag = "  <-- over" if r > S4_BAR else ""
        print("      t=%2d  ratio %.4f%s" % (t, r, flag))
    over = [t for t in range(T_MAX)
            if max(M[i]["delta"][t] for i in ids)
            / min(M[i]["delta"][t] for i in ids) > S4_BAR]
    print("    worst %.4f at t=%d; %d of %d iterations exceed %.1f -> S4 %s"
          % (worst, wt, len(over), T_MAX, S4_BAR, "HIT" if not over else "MISS"))

    print("S5  effective rank at t=16 below its value at t=1")
    hit5 = True
    for i in ids:
        a = M[i]["eff_rank"][:, 1].mean()
        b = M[i]["eff_rank"][:, T_MAX].mean()
        hit5 &= b < a
        print("      %s s%d  t=1 %.2f -> t=16 %.2f   (%.2fx %s)"
              % (i, runs[i]["seed"], a, b, a / b,
                 "collapse" if b < a else "RISE"))
    print("    S5 %s" % ("HIT" if hit5 else "MISS"))

    print("\nscore: " + "  ".join(
        "%s %s" % (k, "HIT" if v else "MISS")
        for k, v in [("S1", hit1), ("S2", hit2), ("S3", hit3),
                     ("S4", not over), ("S5", hit5)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
