#!/bin/bash

# Compare multi-token prediction (MTP) variants A and B against baseline.
# See dev/mtp_single_softmax_proposal.md for the full design and how to read results.
#
# Goal: faster inference (2 tokens per forward pass) while keeping model capability.
# Read the comparison as:
#   - val/bpb and val/mtp_top1_acc must stay ~= baseline (capability constraint)
#   - val/mtp_pair_acc is the prize: greedy speculative acceptance rate,
#     expected decode speedup ~= 1 + pair_acc
# Expectation: variant A (wce) pays a visible bpb tax, variant B (rot) should be near-clean.
#
# Usage: bash runs/mtp_compare.sh
# Skip environment/data setup (already done): SKIP_SETUP=1 bash runs/mtp_compare.sh
# Fewer/more GPUs: NPROC_PER_NODE=4 bash runs/mtp_compare.sh

set -e

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# Setup (skip with SKIP_SETUP=1)
if [ -z "$SKIP_SETUP" ]; then
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate
    # Tokenizer + pretraining shards (see miniseries.sh for shard count notes)
    python -m nanochat.dataset -n 1000
    python -m scripts.tok_train --max-chars=2000000000 --vocab-size=32768
else
    source .venv/bin/activate
fi

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
DEPTH="${DEPTH:-12}"  # d12 is the reference depth where nanochat hyperparameters are tuned

# Note on VRAM: variant B (rot) materializes a second (B,T,V) fp32 logits tensor during
# training. If it OOMs, add --device-batch-size=16 (grad accum keeps total batch size).

# 1) Baseline (control)
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
    --depth=$DEPTH --run=mtp_base_d$DEPTH --model-tag=mtp_base_d$DEPTH

# 2) Variant A: weighted CE on the single softmax (order carried by probability mass)
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
    --depth=$DEPTH --run=mtp_wce0.1_d$DEPTH --model-tag=mtp_wce0.1_d$DEPTH \
    --mtp-variant=wce --mtp-weight=0.1

# 3) Variant B: fixed-rotation second readout frame (separate t+2 distribution, zero params)
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
    --depth=$DEPTH --run=mtp_rot0.3_d$DEPTH --model-tag=mtp_rot0.3_d$DEPTH \
    --mtp-variant=rot --mtp-weight=0.3

# Optional follow-up sweep once the three runs above look sane:
# for W in 0.05 0.2; do
#     torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
#         --depth=$DEPTH --run=mtp_wce${W}_d$DEPTH --model-tag=mtp_wce${W}_d$DEPTH \
#         --mtp-variant=wce --mtp-weight=$W
# done
# torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
#     --depth=$DEPTH --run=mtp_rot0.1_d$DEPTH --model-tag=mtp_rot0.1_d$DEPTH \
#     --mtp-variant=rot --mtp-weight=0.1
