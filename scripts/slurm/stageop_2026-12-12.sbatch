#!/bin/bash
# Stage OP -- the iterated map of the governing cell, measured for the first time.
#
# WHAT THIS IS. The brief ranks architectures by TRACTABILITY, and hshunt's
# reason for choosing tied_no_mlp was "one operator to analyse rather than
# sixteen". That operator has never been analysed: grep over FINDINGS.md,
# LOG.md and STATUS.md returns zero hits for spectral, Jacobian, fixed point or
# contraction, and findings 121-136 all score the model's OUTPUT on rollouts.
# Asked in one line whether to spend ~20 GPU-minutes on it, hshunt answered
# "Yes -- the 3 d320 seeds" on 2026-12-12.
#
# SO THIS JOB TRAINS NOTHING AND GENERATES NOTHING. It is measure_L's
# teacher-forced forward pass with the single shared block unrolled by hand, so
# h_t is available at all 16 applications instead of only the last. Same three
# checkpoints as finding 133 (on $SCRATCH since 2026-11-11), same cached
# instances as 121-136 (runs/stagepos_2026-11-17/instances), so every number is
# comparable to those with no remapping and nothing is re-sampled.
#
# WHAT IT MEASURES, per (run, rho, t): the relative step ||h_{t+1}-h_t||/||h_t||,
# the cosine between successive steps, the participation ratio of the hidden
# state's covariance, and a logit lens readout(norm(h_t)) scored on BOTH DD
# arms -- node positions against the forced set, colour positions against the
# reference colour. Predictions S1-S5 and diagnostics D1-D6 are in
# runs/stageop_2026-12-07/REGISTERED.md, committed at 0b19480 BEFORE hshunt was
# asked and long before this was submitted.
#
# TIME. There is no generation here, which is where 134/136's two GPU-hours
# went (271 s per run on the worst d448 checkpoint, every rollout running to the
# token cap). A teacher-forced pass over 400 instances x 14 bins is a couple of
# minutes per checkpoint; the extra cost over measure_L is 17 readouts and a
# 320x320 accumulation per batch. Thirty minutes is heavy margin for three
# checkpoints, and output is flushed after every (run, rho) so a timeout keeps
# everything measured so far -- stage SIB's LF_summary lesson, where a 2 h
# TIMEOUT meant the summary file was never written at all.
#
# NO VERDICT IS PRINTED HERE. scripts/stageop_fit.py scores S1-S5 afterwards,
# written only from the numbers this prints (RULE8's lesson: never pre-write a
# conclusion a scorer is about to compute).
#
#SBATCH --job-name=stageOp
#SBATCH --partition=sganguli
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/users/hshunt/spin_gnn/%x_%j.out

set -uo pipefail
cd /home/users/hshunt/spin_gnn

# The three seeds of tied_no_mlp L=16 d320, inside the 79. No POS_EXTRA: this
# stage touches no cell outside the published population.
export LOGIC_RUNS="r69,r70,r71"
export LOGIC_OUT="/scratch/users/hshunt/spin_gnn/runs/stageop_2026-12-07"
export LOGIC_INST="/scratch/users/hshunt/spin_gnn/runs/stagepos_2026-11-17/instances"
export LOGIC_BATCH="32"

echo "host=$(hostname)  job=${SLURM_JOB_ID}  runs=${LOGIC_RUNS}"
echo "start $(date '+%F %T')"
git rev-parse --short HEAD
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module purge
module load devel math python/3.12.1 py-pytorch/2.4.1_py312 py-numpy/1.26.3_py312 py-numba/0.60.0_py312 py-scipy/1.12.0_py312
export NUMBA_CACHE_DIR="${SCRATCH}/numba_cache"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo
echo "################ DRY CHECK  $(date '+%T') ################"
python3 scripts/_stageop_dry_check.py
rc=$?
echo "exit=${rc}"
if [ "${rc}" -ne 0 ]; then
  echo "DRY CHECK FAILED -- not measuring anything"
  exit "${rc}"
fi

echo
echo "################ r69-r71, the iterated map  $(date '+%T') ################"
python3 scripts/stageop_score.py
echo "exit=$?"

echo
echo "end $(date '+%F %T')"
