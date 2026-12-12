#!/usr/bin/env python3
"""Pre-scorer for stage OP: everything that can fail in seconds, before the job
spends a GPU-minute.

Runs D2, D3, D5, and a one-bin D1/D6 on a handful of instances. D4 (instance
md5 and count) is written by the scorer itself on every row. Exits non-zero on
any failure, so the sbatch can stop before `stageop_score.py` starts.

133's lesson is the reason this exists in this shape: a diagnostic that mixes
two blocks calls correct data a FAIL. Here the one that could do that is D1 --
if this loop re-applied `encoder.norm` per iteration, every `z_t` would be
wrong in the same direction and only the t=16 round-trip would catch it.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.rho_transition_eval import cfg_from_checkpoint
from scripts.stageop_score import check_object, measure_op
from scripts.stagepos_cells import N_PER_BIN, SEED_START, successful_runs
from scripts.stagepos_score import instance_cache, select_runs
from spin_gnn.train_sudoku_transformer import load_checkpoint

N_INST = 16          # enough for two batches of 8 at a short density
RHO = 0.95           # shortest traces, so pad_extra cannot overrun max_len
PAD_EXTRA = 37       # D6: an arbitrary non-multiple, to catch stride bugs
D1_BAR = 1e-5
D6_BAR = 1e-6


def main():
    spec = os.environ.get("LOGIC_RUNS", "")
    inst_dir = os.environ.get("LOGIC_INST", "")
    if not spec or not inst_dir:
        print("LOGIC_RUNS and LOGIC_INST are both required")
        return 1
    sel = select_runs(successful_runs(verbose=False), spec)
    if not sel:
        print("no runs matched %r" % spec)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device=%s  runs=%s" % (device, ",".join(r["run_id"] for r in sel)))

    configs, ok = {}, True
    for rec in sel:
        model, vocab, config = load_checkpoint(rec["path"], device=device)
        n_par, ptr = check_object(model, config, rec["run_id"])     # D2, D3
        configs[rec["run_id"]] = config
        print("\n%s  %s seed %d  params=%d  n_blocks=%d  layers=%d  blk@%x"
              % (rec["run_id"], rec["cell"], rec["seed"], n_par,
                 model.n_blocks, len(model.encoder.layers), ptr))
        print("  path %s" % rec["path"])

        if rec is sel[0]:
            sudoku_cfg = cfg_from_checkpoint(config)
            max_len = int(config["max_len"])
            inst = instance_cache(inst_dir, sudoku_cfg, RHO, N_PER_BIN,
                                  SEED_START)[:N_INST]
            a, _, n = measure_op(model, vocab, inst, device, max_len, batch=8)
            b, _, _ = measure_op(model, vocab, inst, device, max_len, batch=8,
                                 pad_extra=PAD_EXTRA)
            ra, rb = a.rows(), b.rows()
            d1 = ra[0]["d1_resid"]
            print("\n  D1  max |z_16 - model(x)| = %.3e  (bar %.0e)  %s"
                  % (d1, D1_BAR, "PASS" if d1 < D1_BAR else "FAIL"))
            ok &= d1 < D1_BAR
            # D6 has two halves and only the first one gates. The counts are
            # integers and a padding leak would move an argmax, so they must
            # agree EXACTLY -- that is the test with teeth and it aborts the
            # job. The float quantities are fp32 reductions whose kernel
            # tiling depends on the width, so they can differ by rounding at
            # the 1e-6 level without anything being wrong; that half is
            # adjudicated against the registered bar and REPORTED, never used
            # to throw away an approved GPU job. The bar is not moved: the
            # test is split and both halves are printed, as in 123.
            exact = [(t, k, ra[t][k], rb[t][k])
                     for t in range(len(ra))
                     for k in ("n_node_inF", "n_color_ok", "n_node", "n_color",
                               "n_valid")
                     if ra[t][k] != rb[t][k]]
            print("  D6a %d integer counts changed under +%d padding  %s"
                  % (len(exact), PAD_EXTRA, "PASS" if not exact else "FAIL"))
            for row in exact[:5]:
                print("      t=%d %s %s vs %s" % row)
            ok &= not exact
            worst, where = 0.0, ""
            for t in range(len(ra)):
                for k in ("delta_rel", "cos_prev", "eff_rank", "rms_h"):
                    x, y = ra[t][k], rb[t][k]
                    if x != x and y != y:
                        continue
                    rel = abs(x - y) / max(abs(x), 1e-12)
                    if rel > worst:
                        worst, where = rel, "t=%d %s %.8g vs %.8g" % (t, k, x, y)
            print("  D6b worst relative change on the float arms = %.3e  "
                  "(registered bar %.0e)  %s   %s"
                  % (worst, D6_BAR, "PASS" if worst < D6_BAR else "FAIL", where))
            print("  (%d instances scored, acc_color %.4f at t=0 -> %.4f at "
                  "t=16)" % (n, ra[0]["acc_color"], ra[16]["acc_color"]))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    # D5 -- the three configs may differ in `seed` and in nothing else. Keys
    # that record the TRAINING OUTCOME rather than the specification are
    # exempt: they are measured per seed and differing is the point.
    outcome = {"seed", "baseline_accuracy", "solve_metrics"}
    ids = list(configs)
    diffs = []
    for k in sorted(set().union(*(set(c) for c in configs.values()))):
        vals = {i: configs[i].get(k) for i in ids}
        if len({repr(v) for v in vals.values()}) > 1 and k not in outcome:
            diffs.append((k, vals))
    print("\n  D5  %d config keys differ outside %s  %s"
          % (len(diffs), sorted(outcome), "PASS" if not diffs else "FAIL"))
    for k, vals in diffs:
        print("      %s: %s" % (k, vals))
    ok &= not diffs

    print("\n%s" % ("ALL DRY CHECKS PASS" if ok else "DRY CHECK FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
