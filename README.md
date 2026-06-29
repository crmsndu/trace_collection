# Claude Code SWE-bench Trace Collection

This workspace contains a small runner for collecting Claude Code trajectories on
`SWE-bench/SWE-bench_Verified`.

Key choices:

- Claude Code is installed into a derived Docker image with the native installer,
  pinned to `2.1.195`.
- The host machine's `claude` binary is not copied into Docker and is not used
  for benchmark generation.
- The model is pinned to `claude-opus-4-8` instead of relying on a moving alias.
- Agent containers run on an internal Docker network. They can reach only a
  local CONNECT proxy named `proxy`; the proxy allows `api.anthropic.com:443` and
  logs blocked attempts.
- Claude Code is run with `--bare --disable-slash-commands --strict-mcp-config`
  in bypass mode. We avoid `--safe-mode` for subagent profiling because it can
  suppress Claude Code's normal agent/customization surface.
- `--subagent-mode encourage` uses Claude Code's normal built-in subagents only;
  it does not inject custom SWE-bench agents. `--subagent-mode disable` disables
  subagents while leaving the main agent's normal local-code tool surface intact.
- The runner records `trajectory.jsonl`, `patch.diff`, `metadata.json`,
  optional `claude-debug.log`, `proxy.log`, and a SWE-bench-compatible
  `predictions.jsonl`.

## Setup

Use a Python 3.10+ environment with the local SWE-bench checkout installed:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ../SWE-bench
uv pip install -e .
```

The runner uses the current `ANTHROPIC_API_KEY`.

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
