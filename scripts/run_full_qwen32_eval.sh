#!/usr/bin/env bash
set -euo pipefail

ROOT=${TRACE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BROWSECOMP=${BROWSECOMP_ROOT:-"$ROOT/../BrowseComp-Plus"}
PY=${BROWSECOMP_PYTHON:-"$BROWSECOMP/.venv/bin/python"}
WRAPPER="$ROOT/scripts/evaluate_browsecomp_vllm_options.py"
RUN_BASE="$ROOT/runs/browsecomp-plus/claude-code-opus48-qwen3-8b"
DISABLE_RUN_ID=${BROWSECOMP_DISABLE_RUN_ID:-browsecomp-opus48-qwen3-8b-full-disable-c16}
ENCOURAGE_RUN_ID=${BROWSECOMP_ENCOURAGE_RUN_ID:-browsecomp-opus48-qwen3-8b-full-encourage-c16}
EVAL_DIR=${BROWSECOMP_EVAL_DIR:-"$ROOT/evals/browsecomp-plus-qwen3-32b-full"}
GT=${BROWSECOMP_GROUND_TRUTH:-"$BROWSECOMP/data/browsecomp_plus_decrypted.jsonl"}
QREL="$BROWSECOMP/topics-qrels/qrel_evidence.txt"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
export PYTHONUNBUFFERED=1

mkdir -p "$EVAL_DIR"

common_args=(
  --evaluate-run-script "$BROWSECOMP/scripts_evaluation/evaluate_run.py"
  --vllm-disable-custom-all-reduce
  --input_dir
)

judge_args=(
  --ground_truth "$GT"
  --eval_dir "$EVAL_DIR"
  --qrel_evidence "$QREL"
  --model Qwen/Qwen3-32B
  --tensor_parallel_size 2
  --batch_size 16
  --max_output_tokens 1024
  --force
)

echo "[$(date -Is)] Evaluating disable full run with Qwen/Qwen3-32B"
"$PY" "$WRAPPER" "${common_args[@]}" "$RUN_BASE/$DISABLE_RUN_ID" "${judge_args[@]}"

echo "[$(date -Is)] Evaluating encourage full run with Qwen/Qwen3-32B"
"$PY" "$WRAPPER" "${common_args[@]}" "$RUN_BASE/$ENCOURAGE_RUN_ID" "${judge_args[@]}"

echo "[$(date -Is)] Qwen3-32B full evaluation finished"
