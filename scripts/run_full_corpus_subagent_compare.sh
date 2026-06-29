#!/usr/bin/env bash
set -uo pipefail

cd /usr/scratch/zdu90/projects/trace_collection || exit 1

export UV_CACHE_DIR=/usr/scratch/zdu90/projects/trace_collection/.uv-cache
export HF_HOME=/usr/scratch/zdu90/projects/trace_collection/.hf-cache
export HF_DATASETS_CACHE=/usr/scratch/zdu90/projects/trace_collection/.hf-cache/datasets
export HF_DATASETS_OFFLINE=1

FORCE_RUN_ID=verified-full-c8-subagent-encourage-force-nobare-noweb-v1
DISABLE_RUN_ID=verified-full-c8-subagent-disable-nobare-noweb-v1
OUTPUT_ROOT=runs/claude-opus48

run_profile() {
  local run_id=$1
  local mode=$2
  local run_dir="${OUTPUT_ROOT}/${run_id}"
  local log_path="${run_dir}/tmux.log"

  mkdir -p "${run_dir}"
  {
    echo "[full] start ${run_id} mode=${mode} $(date -Is)"
    .venv/bin/python -m claude_swebench_runner.run \
      --dataset-name SWE-bench/SWE-bench_Verified \
      --split test \
      --run-id "${run_id}" \
      --subagent-mode "${mode}" \
      --max-agent-seconds 3600 \
      --max-turns 200 \
      --max-workers 8 \
      --evaluate \
      --eval-timeout 1800
    local status=${PIPESTATUS[0]}
    echo "[full] runner exit ${run_id} status=${status} $(date -Is)"
    if [[ -f "${run_dir}/evaluation_report.json" ]]; then
      .venv/bin/python -m claude_swebench_runner.analyze_runs \
        "${run_dir}" \
        --output "${run_dir}/analysis.json"
      echo "[full] analysis written ${run_dir}/analysis.json"
    else
      echo "[full] missing evaluation_report.json for ${run_id}"
    fi
    return "${status}"
  } 2>&1 | tee -a "${log_path}"
  return "${PIPESTATUS[0]}"
}

run_profile "${FORCE_RUN_ID}" encourage
force_status=$?

run_profile "${DISABLE_RUN_ID}" disable
disable_status=$?

.venv/bin/python - <<'PY'
import json
from pathlib import Path

root = Path("runs/claude-opus48")
force = root / "verified-full-c8-subagent-encourage-force-nobare-noweb-v1"
disable = root / "verified-full-c8-subagent-disable-nobare-noweb-v1"
if not (force / "analysis.json").exists() or not (disable / "analysis.json").exists():
    raise SystemExit("analysis missing; skipping comparison")

force_analysis = json.loads((force / "analysis.json").read_text())["runs"][0]
disable_analysis = json.loads((disable / "analysis.json").read_text())["runs"][0]
force_report = json.loads((force / "evaluation_report.json").read_text())
disable_report = json.loads((disable / "evaluation_report.json").read_text())

force_resolved = set(force_report.get("resolved_ids", []))
disable_resolved = set(disable_report.get("resolved_ids", []))
comparison = {
    "force_run": str(force),
    "disable_run": str(disable),
    "force_totals": force_analysis["totals"],
    "disable_totals": disable_analysis["totals"],
    "resolved_overlap": sorted(force_resolved & disable_resolved),
    "force_only_resolved": sorted(force_resolved - disable_resolved),
    "disable_only_resolved": sorted(disable_resolved - force_resolved),
    "force_empty_patch_ids": sorted(force_report.get("empty_patch_ids", [])),
    "disable_empty_patch_ids": sorted(disable_report.get("empty_patch_ids", [])),
}
out = root / "subagent_comparison_full_c8_force_vs_disable_nobare_noweb_v1.json"
out.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
print(f"[full] comparison written {out}")
PY

if [[ "${force_status}" -ne 0 || "${disable_status}" -ne 0 ]]; then
  exit 1
fi
