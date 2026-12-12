#!/usr/bin/env python3
"""Stage OP -- measure the iterated map `h_{t+1} = F(h_t)` of the governing cell.

Registered in `runs/stageop_2026-12-07/REGISTERED.md` BEFORE this ran. hshunt
approved the three `tied_no_mlp L=16 d320` seeds on 2026-12-12.

NOTHING IS TRAINED AND NOTHING IS GENERATED. This is `measure_L`'s
teacher-forced forward pass with the single shared block unrolled by hand, so
the hidden state is available at every one of the 16 applications instead of
only after the last. Same checkpoints as 133, same cached instances as
121-136, so every number here is comparable to those without a remapping.

What is written, one row per (run, rho, t):

  delta_rel   M1  ||h_{t+1} - h_t||_F / ||h_t||_F, pooled over valid positions
  cos_prev    M2  cos(h_{t+1} - h_t, h_t - h_{t-1}), pooled the same way
  eff_rank    M3  participation ratio (sum s)^2 / sum s^2 of the hidden-state
                  covariance at iteration t, out of d_model = 320
  acc_node_inF M4 logit-lens stopping arm: readout(norm(h_t)) argmaxes to a node
                  DD has forced
  acc_color   M4  logit-lens RULE arm: argmaxes to the reference colour, on the
                  forced emissions (every colour position of a DD trace is one)

Diagnostics folded in: D1 (`d1_resid`, this loop's t=16 logits against
`model(x)`), D2/D3 (asserted at load, printed), D4 (instance counts). D5 and D6
are in `scripts/_stageop_dry_check.py`, which the job runs first.

  LOGIC_OUT=... LOGIC_INST=... LOGIC_RUNS=r69,r70,r71 python3 scripts/stageop_score.py
"""

import csv
import glob
import hashlib
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.rho_transition_eval import cfg_from_checkpoint
from scripts.stagelogic_score import logic_schema
from scripts.stagepos_cells import N_PER_BIN, RHO_GRID, SEED_START, successful_runs
from scripts.stagepos_score import _run_cols, instance_cache, select_runs
from spin_gnn.sudoku_tokens import encode_instance
from spin_gnn.train_sudoku_transformer import load_checkpoint

# The governing cell, from runs/stageop_2026-12-07/REGISTERED.md. Checked
# rather than assumed: a path glob keyed on width would match d0192 too (the
# tag dir puts width before arch_mode), so this keys on the config.
EXPECT = {"arch_mode": "tied_no_mlp", "num_layers": 16, "d_model": 320,
          "n_trainable_params": 613818}


def check_object(model, config, run_id):
    """D2 and D3 -- one operator, applied num_layers times, demonstrated."""
    bad = {k: config.get(k) for k, v in EXPECT.items() if config.get(k) != v}
    if bad:
        raise SystemExit("%s is not the governing cell: %s (want %s)"
                         % (run_id, bad, {k: EXPECT[k] for k in bad}))
    if not model.tied:
        raise SystemExit("%s: model.tied is False" % run_id)
    if model.n_blocks != 1 or len(model.encoder.layers) != 1:
        raise SystemExit("%s: n_blocks=%d, %d encoder layers -- not ONE operator"
                         % (run_id, model.n_blocks, len(model.encoder.layers)))
    if model.n_iters != EXPECT["num_layers"]:
        raise SystemExit("%s: n_iters=%d" % (run_id, model.n_iters))
    if model.loop_scale is not None:
        raise SystemExit("%s: loop_scale is set -- stage LOOP's feedback term "
                         "is inside the iteration and this is not that map"
                         % run_id)
    if model.det_scale is not None:
        raise SystemExit("%s: determinacy channel is on" % run_id)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_par != EXPECT["n_trainable_params"]:
        raise SystemExit("%s: %d trainable params, config says %d"
                         % (run_id, n_par, EXPECT["n_trainable_params"]))
    blk = model.encoder.layers[0]
    return n_par, blk.self_attn.in_proj_weight.data_ptr()


def prepare(instances, vocab, max_len):
    """Per instance: tokens, the logits positions to score, and what to want.

    Mirrors measure_L's alignment exactly -- the prediction for schema entry p
    is read at absolute position `rs - 1 + p`, where `rs` is the first token
    after BEGIN_REASONING -- so a drift here would show up as D1 passing while
    every accuracy was shifted by one.
    """
    out, n_skipped = [], 0
    for adj, _colors, hints, trace in instances:
        toks = encode_instance(adj, trace, vocab)
        if len(toks) > max_len:
            n_skipped += 1
            continue
        schema = logic_schema(trace, vocab)
        rs = int(np.flatnonzero(toks == vocab.BEGIN_REASONING)[0]) + 1
        if len(toks) - rs != len(schema):
            raise SystemExit("schema/token mismatch: %d scored positions, %d "
                             "schema entries" % (len(toks) - rs, len(schema)))
        pos = np.arange(rs - 1, len(toks) - 1, dtype=np.int64)
        true_tok = np.array([e[4] for e in schema], dtype=np.int64)
        is_node = np.array([e[0] == "node" for e in schema], dtype=bool)
        is_color = np.array([e[0] == "color" for e in schema], dtype=bool)
        # (n_node_entries, vocab) -- True where that token names a node DD has
        # forced at this deduction index.
        nrows = np.flatnonzero(is_node)
        allowed = np.zeros((len(nrows), vocab.size), dtype=bool)
        for k, p in enumerate(nrows):
            for nd in schema[p][3]:
                allowed[k, vocab.node_token(int(nd))] = True
        out.append(dict(toks=toks, pos=pos, true_tok=true_tok, is_node=is_node,
                        is_color=is_color, node_rows=nrows, allowed=allowed))
    return out, n_skipped


class Accum:
    """Float64 accumulators, pooled over every valid position in the bin.

    Pooled rather than per-instance-averaged on purpose: 126 showed that an
    average over positions is length-weighted, and trace length moves 3 -> 32
    blanks across the grid. A pooled ratio of sums has no such weight.
    """

    def __init__(self, n_iters, d_model, device):
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.T = n_iters + 1
        self.sq_h = z(self.T)              # sum ||h_t||^2
        self.sq_d = z(n_iters)             # sum ||h_{t+1} - h_t||^2
        self.dot = z(n_iters)              # sum <delta_t, delta_{t-1}>
        self.cnt = z(self.T)               # valid positions
        self.s1 = z(self.T, d_model)
        self.s2 = z(self.T, d_model, d_model)
        self.n_node = np.zeros(self.T, dtype=np.int64)
        self.n_node_inF = np.zeros(self.T, dtype=np.int64)
        self.n_color = np.zeros(self.T, dtype=np.int64)
        self.n_color_ok = np.zeros(self.T, dtype=np.int64)
        self.d1 = 0.0

    def state(self, t, hm):
        # Reductions in fp32 (torch reduces pairwise, so the error over 5e6
        # elements is ~1e-5 relative) but accumulated across batches in fp64,
        # because the bin-level sums run to 1e9 and a running fp32 total would
        # stop growing. The 320x320 matmul stays fp32 on purpose: fp64 matmul
        # is 1/32 rate on the consumer cards in this partition.
        self.sq_h[t] += (hm * hm).sum().double()
        self.cnt[t] += hm.shape[0]
        self.s1[t] += hm.sum(0).double()
        self.s2[t] += (hm.T @ hm).double()

    def step(self, t, dm, prev):
        self.sq_d[t] += (dm * dm).sum().double()
        if prev is not None:
            self.dot[t] += (dm * prev).sum().double()

    def lens(self, t, pred, inst):
        got = pred[inst["pos"]]
        nr = inst["node_rows"]
        if len(nr):
            self.n_node[t] += len(nr)
            self.n_node_inF[t] += int(inst["allowed"][np.arange(len(nr)),
                                                      got[nr]].sum())
        cm = inst["is_color"]
        self.n_color[t] += int(cm.sum())
        self.n_color_ok[t] += int((got[cm] == inst["true_tok"][cm]).sum())

    def rows(self):
        sq_h = self.sq_h.cpu().numpy()
        sq_d = self.sq_d.cpu().numpy()
        dot = self.dot.cpu().numpy()
        cnt = self.cnt.cpu().numpy()
        out = []
        for t in range(self.T):
            mu = (self.s1[t] / max(cnt[t], 1.0))
            cov = self.s2[t] / max(cnt[t], 1.0) - torch.outer(mu, mu)
            ev = torch.linalg.eigvalsh(cov).clamp_min(0.0)
            pr = float((ev.sum() ** 2) / (ev * ev).sum().clamp_min(1e-300))
            delta = (float(np.sqrt(sq_d[t] / sq_h[t])) if t < self.T - 1
                     and sq_h[t] > 0 else float("nan"))
            cos = (float(dot[t] / np.sqrt(sq_d[t] * sq_d[t - 1]))
                   if 0 < t < self.T - 1 and sq_d[t] > 0 and sq_d[t - 1] > 0
                   else float("nan"))
            out.append(dict(
                t=t, delta_rel=delta, cos_prev=cos, eff_rank=pr,
                rms_h=float(np.sqrt(sq_h[t] / max(cnt[t], 1.0))),
                n_valid=int(cnt[t]),
                n_node=int(self.n_node[t]), n_node_inF=int(self.n_node_inF[t]),
                n_color=int(self.n_color[t]), n_color_ok=int(self.n_color_ok[t]),
                acc_node_inF=(self.n_node_inF[t] / self.n_node[t]
                              if self.n_node[t] else float("nan")),
                acc_color=(self.n_color_ok[t] / self.n_color[t]
                           if self.n_color[t] else float("nan")),
                d1_resid=self.d1))
        return out


@torch.no_grad()
def measure_op(model, vocab, instances, device, max_len, batch=32, pad_extra=0):
    """Unroll the shared block, accumulating M1-M4 over the whole bin.

    `pad_extra` widens every batch with trailing padding and must not change a
    single number: that is D6, and the dry check uses it rather than a second
    copy of this loop.
    """
    prepared, n_skipped = prepare(instances, vocab, max_len)
    acc = Accum(model.n_iters, model.pos_embed.shape[1], device)
    blk = model.encoder.layers[0]

    for s in range(0, len(prepared), batch):
        chunk = prepared[s:s + batch]
        width = max(len(c["toks"]) for c in chunk) + pad_extra
        if width > model.pos_embed.shape[0]:
            raise SystemExit("width %d exceeds max_len %d (pad_extra=%d)"
                             % (width, model.pos_embed.shape[0], pad_extra))
        buf = torch.zeros(len(chunk), width, dtype=torch.long, device=device)
        vmask = torch.zeros(len(chunk), width, dtype=torch.bool, device=device)
        for i, c in enumerate(chunk):
            buf[i, :len(c["toks"])] = torch.from_numpy(c["toks"])
            vmask[i, :len(c["toks"])] = True
        # measure_L calls model(buf) with valid_mask=None, so there is no
        # key-padding mask and the causal mask is what keeps the zero padding
        # (which sits at the END of every row) out of every real position.
        causal = torch.triu(torch.ones(width, width, dtype=torch.bool,
                                       device=device), diagonal=1)

        h = model.token_embed(buf) + model.pos_embed[:width]
        acc.state(0, h[vmask])
        preds = [model.readout(model.encoder.norm(h)).argmax(-1).cpu().numpy()]
        prev_d = None
        for t in range(model.n_iters):
            h_new = blk(h, src_mask=causal, src_key_padding_mask=None)
            d = (h_new - h)[vmask]
            acc.step(t, d, prev_d)
            prev_d, h = d, h_new
            acc.state(t + 1, h[vmask])
            preds.append(model.readout(model.encoder.norm(h))
                         .argmax(-1).cpu().numpy())

        ref = model(buf)
        if isinstance(ref, tuple):
            ref = ref[0]
        z16 = model.readout(model.encoder.norm(h))
        acc.d1 = max(acc.d1, float((z16 - ref).abs().max()))

        for t, pred in enumerate(preds):
            for i, c in enumerate(chunk):
                acc.lens(t, pred[i], c)
    return acc, n_skipped, len(prepared)


def inst_path(inst_dir, rho):
    """The pickle `instance_cache` just read, found by globbing rather than by
    re-deriving its name.

    D4 hashes the file on disk, so it has to name the same file the loader
    opened. The first attempt re-typed the format string and got two details
    wrong (1e5 instead of 1e4 for the density, a hard-coded seed suffix
    instead of SEED_START % 1000000), which is how job 55634558 died on its
    first bin. Matching on the density alone and asserting a unique hit cannot
    drift from stagepos_score.py the way a second copy of the expression can.
    """
    pat = os.path.join(inst_dir, "inst_rho%05d_n%d_s*.pkl"
                       % (round(rho * 10000), N_PER_BIN))
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise SystemExit("D4: %d files match %s (expected exactly 1)"
                         % (len(hits), pat))
    return hits[0]


def main():
    out_dir = os.environ.get("LOGIC_OUT") or ""
    inst_dir = os.environ.get("LOGIC_INST") or ""
    if not out_dir or not inst_dir:
        raise SystemExit("LOGIC_OUT and LOGIC_INST are both required")
    spec = os.environ.get("LOGIC_RUNS", "")
    if not spec:
        raise SystemExit("LOGIC_RUNS is required -- this stage is three named "
                         "checkpoints, never 'all'")
    batch = int(os.environ.get("LOGIC_BATCH", "32"))
    tag = spec.replace(",", "-")
    if not os.path.isdir(inst_dir):
        raise SystemExit("LOGIC_INST=%s does not exist -- stage OP reuses stage "
                         "POS's cached instances and never rebuilds them" % inst_dir)
    os.makedirs(out_dir, exist_ok=True)

    sel = select_runs(successful_runs(verbose=True), spec)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\ndevice=%s  runs=%d  bins=%d  n_per_bin=%d  batch=%d  tag=%s"
          % (device, len(sel), len(RHO_GRID), N_PER_BIN, batch, tag))

    path = os.path.join(out_dir, "OP_traj_%s.csv" % tag)
    holder = [None, None]
    t_all = time.time()
    for ri, rec in enumerate(sel):
        model, vocab, config = load_checkpoint(rec["path"], device=device)
        n_par, ptr = check_object(model, config, rec["run_id"])
        sudoku_cfg = cfg_from_checkpoint(config)
        max_len = int(config["max_len"])
        cols = _run_cols(rec)
        print("\n=== [%d/%d] %s  %s seed %d  acc=%.4f  in79=%s  params=%d  "
              "n_blocks=%d  blk@%x ==="
              % (ri + 1, len(sel), rec["run_id"], rec["cell"], rec["seed"],
                 rec["val_acc"], rec["in79"], n_par, model.n_blocks, ptr))
        for rho in RHO_GRID:
            t0 = time.time()
            inst = instance_cache(inst_dir, sudoku_cfg, rho, N_PER_BIN, SEED_START)
            with open(inst_path(inst_dir, rho), "rb") as fh:   # D4
                md5 = hashlib.md5(fh.read()).hexdigest()
            acc, n_skip, n_used = measure_op(model, vocab, inst, device,
                                             max_len, batch)
            base = dict(cols, rho=float(rho), n_instances=len(inst),
                        n_scored=n_used, n_skipped=n_skip, inst_md5=md5)
            rr = acc.rows()
            for row in rr:
                r = dict(base, **row)
                if holder[0] is None:
                    holder[0] = open(path, "w", newline="")
                    holder[1] = csv.DictWriter(holder[0], fieldnames=list(r))
                    holder[1].writeheader()
                holder[1].writerow(r)
            holder[0].flush()
            print("  rho=%.2f n=%d  delta_0=%.4f delta_15=%.5f  "
                  "effrank %5.1f->%5.1f  acc_color %.4f->%.4f  D1=%.2e  %.1fs"
                  % (rho, n_used, rr[0]["delta_rel"], rr[15]["delta_rel"],
                     rr[1]["eff_rank"], rr[16]["eff_rank"],
                     rr[0]["acc_color"], rr[16]["acc_color"],
                     rr[0]["d1_resid"], time.time() - t0))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if holder[0] is not None:
        holder[0].close()
    print("\nwrote %s" % os.path.basename(path))
    print("total %.1f min" % ((time.time() - t_all) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
