# Claude Code Trace Collection

This workspace contains small runners for collecting Claude Code trajectories on
`SWE-bench/SWE-bench_Verified` and BrowseComp-Plus.

Key choices:

- Claude Code is installed into a derived Docker image with the native installer,
  pinned to `2.1.195`.
- The host machine's `claude` binary is not copied into Docker and is not used
  for benchmark generation.
- The model is pinned to `claude-opus-4-8` instead of relying on a moving alias.
- SWE-bench experiment containers run on an internal Docker network. They can reach
  Anthropic only through a local CONNECT proxy named `proxy`; the proxy allows
  `api.anthropic.com:443` and logs blocked attempts.
- SWE-bench Claude Code is run with `--bare --disable-slash-commands --strict-mcp-config`
  in bypass mode. We avoid `--safe-mode` for subagent profiling because it can
  suppress Claude Code's normal agent/customization surface.
- BrowseComp-Plus uses `--disable-slash-commands --strict-mcp-config`
  with `dontAsk` permissions and a per-run settings file that denies built-in
  tools while allowing only the BrowseComp MCP search tool in the disable
  profile. Subagent profiling is explicit: `--subagent-mode disable` disables
  subagent tools; `--subagent-mode encourage` exposes the delegation tool plus
  one run-local `browsecomp-researcher` subagent whose own tool allowlist
  contains only the BrowseComp MCP tools for that run.
- In the SWE-bench runner, `--subagent-mode encourage` uses Claude Code's normal
  built-in subagents only; it does not inject custom SWE-bench agents.
  `--subagent-mode disable` disables subagents while leaving the main agent's
  normal local-code tool surface intact.
- The SWE-bench runner records `trajectory.jsonl`, `patch.diff`,
  `metadata.json`, optional `claude-debug.log`, `proxy.log`, and a
  SWE-bench-compatible `predictions.jsonl`.

## Setup

Use a Python 3.10+ environment with the local SWE-bench checkout installed:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ../SWE-bench
uv pip install -e .
```

The runner uses the current `ANTHROPIC_API_KEY`.

The runners inherit cache environment variables already set by the shell
(`HF_HOME`, `HF_DATASETS_CACHE`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TORCH_HOME`,
`TRITON_CACHE_DIR`, and similar library-specific settings). Do not put model
caches or virtualenv caches in this repository; set cache variables in your
login shell or job launcher if the machine has a preferred scratch/cache volume.

## Run A Few Instances

```bash
python -m claude_swebench_runner.run \
  --dataset-name SWE-bench/SWE-bench_Verified \
  --split test \
  --instance-ids sympy__sympy-20590 \
  --run-id claude-opus48-smoke \
  --max-agent-seconds 3600 \
  --max-turns 80 \
  --max-workers 1 \
  --evaluate
```

If you omit `--instance-ids`, use `--limit N` to run the first `N` Verified
instances. Outputs are under `runs/claude-opus48/<run-id>/`.

## Notes

The first run will pull SWE-bench images, pull `python:3.12-slim` for the proxy,
and build per-instance Claude Code images. This requires Docker and network
access during image preparation. During agent execution, only the proxy path to
Anthropic API traffic is available to the agent container.

## BrowseComp-Plus With Qwen3-Embedding-8B

This path runs Claude Code in clean Docker containers with a fresh home
directory and uses only `ANTHROPIC_API_KEY` for auth. The retriever is the
BrowseComp-Plus MCP server, started from the BrowseComp-Plus checkout. Claude
Code is configured with `alwaysLoad` MCP, `dontAsk` permissions, and a per-run
settings file. The disable profile exposes only `mcp__browsecomp__search`; the
encourage profile also exposes the Claude Code delegation tool and a run-local
MCP-only subagent.

Prepare the BrowseComp-Plus checkout first. Use the setup in that repository;
it owns its Python environment, index download, and Java requirement. The
Qwen3-FAISS MCP path does not use Java as the retriever backend, but
BrowseComp-Plus imports the BM25/Pyserini searcher module when the MCP server
starts, and that repository documents Java 21 as a dependency. If system Java is
older and you do not have sudo, install OpenJDK 21 through conda/mamba and
export `JAVA_HOME` to that environment:

```bash
cd ../BrowseComp-Plus
uv sync
source .venv/bin/activate
uv pip install --no-build-isolation flash-attn
conda install -c conda-forge openjdk=21  # optional, only if Java 21 is missing
export JAVA_HOME="$CONDA_PREFIX"          # or another Java 21 installation root
export PATH="$JAVA_HOME/bin:$PATH"
python scripts_build_index/decrypt_dataset.py \
  --output data/browsecomp_plus_decrypted.jsonl \
  --generate-tsv topics-qrels/queries.tsv
bash scripts_build_index/download_indexes.sh
```

For cleaner shell usage from this repo, define paths once:

```bash
export BROWSECOMP_ROOT="$(cd ../BrowseComp-Plus && pwd)"
export BROWSECOMP_PYTHON="$BROWSECOMP_ROOT/.venv/bin/python"
```

Start the Qwen3-Embedding-8B MCP server from the BrowseComp-Plus checkout. The
server is usually the BrowseComp-Plus `searcher/mcp_server.py`; this runner just
points Claude Code at its MCP URL. Use `tmux` or your cluster's process manager
for long experiments.

```bash
cd "$BROWSECOMP_ROOT"
CUDA_VISIBLE_DEVICES=1 \
"$BROWSECOMP_PYTHON" -u \
  searcher/mcp_server.py \
  --searcher-type faiss \
  --index-path "$BROWSECOMP_ROOT/indexes/qwen3-embedding-8b/corpus.shard*.pkl" \
  --model-name Qwen/Qwen3-Embedding-8B \
  --normalize \
  --transport streamable-http \
  --port 18080 \
  --k 5 \
  --snippet-max-tokens 512
```

Then run Claude Code from this repo against that MCP URL:

```bash
python -m claude_swebench_runner.browsecomp_plus \
  --browsecomp-path "$BROWSECOMP_ROOT" \
  --query-file "$BROWSECOMP_ROOT/topics-qrels/queries.tsv" \
  --mcp-url http://127.0.0.1:18080/mcp \
  --agent-network host \
  --limit 1 \
  --subagent-mode disable \
  --run-id browsecomp-opus48-qwen3-8b-smoke \
  --max-workers 1 \
  --max-agent-seconds 7200 \
  --max-turns 120
```

Run the matched subagent profile by changing only the mode and run id:

```bash
python -m claude_swebench_runner.browsecomp_plus \
  --browsecomp-path "$BROWSECOMP_ROOT" \
  --query-file "$BROWSECOMP_ROOT/topics-qrels/queries.tsv" \
  --mcp-url http://127.0.0.1:18080/mcp \
  --agent-network host \
  --limit 1 \
  --subagent-mode encourage \
  --run-id browsecomp-opus48-qwen3-8b-smoke-subagents \
  --max-workers 1 \
  --max-agent-seconds 7200 \
  --max-turns 120
```

Outputs are written under
`runs/browsecomp-plus/claude-code-opus48-qwen3-8b/<run-id>/`. The root of that
directory contains `run_*.json` files in the format expected by
BrowseComp-Plus evaluation; raw Claude Code streams, prompts, debug logs, and
session archives are under `traces/`. Run evaluation from the BrowseComp-Plus
checkout with:

```bash
python scripts_evaluation/evaluate_run.py \
  --input_dir ../trace_collection/runs/browsecomp-plus/claude-code-opus48-qwen3-8b/browsecomp-opus48-qwen3-8b-smoke \
  --ground_truth data/browsecomp_plus_decrypted.jsonl
```

For Qwen3-32B evaluation on machines where vLLM's custom all-reduce path fails,
use this repo's thin wrapper rather than editing BrowseComp-Plus:

```bash
TRACE_ROOT="$(pwd)" \
BROWSECOMP_ROOT="$BROWSECOMP_ROOT" \
BROWSECOMP_PYTHON="$BROWSECOMP_PYTHON" \
scripts/run_full_qwen32_eval.sh
```

Pass `--image` to reuse a prebuilt Claude Code experiment image, or
`--docker-base-image` to build from a cluster-specific CUDA/PyTorch base image.
