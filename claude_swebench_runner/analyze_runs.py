from __future__ import annotations

import argparse
import json
import re
import tarfile
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


SUBAGENT_TOKENS_RE = re.compile(r"subagent_tokens:\s*(\d+)")
SUBAGENT_TOOL_USES_RE = re.compile(r"tool_uses:\s*(\d+)")
SUBAGENT_DURATION_RE = re.compile(r"duration_ms:\s*(\d+)")


def scan_session_archive(archive_path: Path) -> dict[str, int]:
    summary = {
        "session_file_count": 0,
        "subagent_session_files": 0,
        "sidechain_records": 0,
    }
    if not archive_path.exists():
        return summary
    try:
        with tarfile.open(archive_path) as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                summary["session_file_count"] += 1
                is_subagent_file = "/subagents/" in member.name
                if is_subagent_file:
                    summary["subagent_session_files"] += 1
                if not member.name.endswith(".jsonl"):
                    continue
                f = tar.extractfile(member)
                if not f:
                    continue
                for line in f.read().decode("utf-8", errors="replace").splitlines():
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("isSidechain") is True:
                        summary["sidechain_records"] += 1
    except tarfile.TarError:
        pass
    return summary


def iter_text_blocks(content: Any):
    if isinstance(content, str):
        yield content
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                yield str(item.get("text") or "")
            else:
                yield str(item)


def parse_subagent_usage(content: Any) -> dict[str, int]:
    text = "\n".join(iter_text_blocks(content))
    return {
        "subagent_tokens": sum(int(m.group(1)) for m in SUBAGENT_TOKENS_RE.finditer(text)),
        "subagent_reported_tool_uses": sum(
            int(m.group(1)) for m in SUBAGENT_TOOL_USES_RE.finditer(text)
        ),
        "subagent_duration_ms": sum(
            int(m.group(1)) for m in SUBAGENT_DURATION_RE.finditer(text)
        ),
    }


def summarize_instance(instance_dir: Path) -> dict[str, Any]:
    metadata = load_json(instance_dir / "metadata.json")
    trajectory_path = instance_dir / "trajectory.jsonl"
    result_event: dict[str, Any] | None = None
    tool_counts: dict[str, int] = {}
    init_tools: list[str] = []
    init_agents: list[str] = []
    subagent_tool_uses = 0
    subagent_usage = {
        "subagent_tokens": 0,
        "subagent_reported_tool_uses": 0,
        "subagent_duration_ms": 0,
    }
    web_search_requests = 0
    web_fetch_requests = 0
    web_tool_uses = 0
    tool_use_names_by_id: dict[str, str] = {}

    for event in iter_jsonl(trajectory_path):
        if event.get("type") == "system" and event.get("subtype") == "init":
            init_tools = list(event.get("tools") or [])
            init_agents = [
                item.get("name") if isinstance(item, dict) else str(item)
                for item in event.get("agents") or []
            ]
        message = event.get("message") or {}
        for content in message.get("content") or []:
            if content.get("type") == "tool_use":
                name = content.get("name", "")
                tool_counts[name] = tool_counts.get(name, 0) + 1
                tool_use_id = content.get("id")
                if tool_use_id:
                    tool_use_names_by_id[tool_use_id] = name
                if name in {"Agent", "Task"}:
                    subagent_tool_uses += 1
                if name in {"WebFetch", "WebSearch"}:
                    web_tool_uses += 1
            elif content.get("type") == "tool_result":
                tool_name = tool_use_names_by_id.get(content.get("tool_use_id") or "")
                if tool_name in {"Agent", "Task"}:
                    usage_delta = parse_subagent_usage(content.get("content"))
                    tool_use_result = event.get("tool_use_result") or {}
                    usage_delta["subagent_tokens"] += int(
                        tool_use_result.get("totalTokens") or 0
                    )
                    usage_delta["subagent_reported_tool_uses"] += int(
                        tool_use_result.get("totalToolUseCount") or 0
                    )
                    usage_delta["subagent_duration_ms"] += int(
                        tool_use_result.get("totalDurationMs") or 0
                    )
                    for key, value in usage_delta.items():
                        subagent_usage[key] += value
        if event.get("type") == "result":
            result_event = event
            usage = event.get("usage") or {}
            server_tools = usage.get("server_tool_use") or {}
            web_search_requests += int(server_tools.get("web_search_requests") or 0)
            web_fetch_requests += int(server_tools.get("web_fetch_requests") or 0)

    usage = (result_event or {}).get("usage") or {}
    model_usage = (result_event or {}).get("modelUsage") or {}
    session_archive = metadata.get("claude_session_archive")
    session_summary = (
        scan_session_archive(Path(session_archive)) if session_archive else {}
    )
    return {
        "instance_id": metadata["instance_id"],
        "completed": metadata.get("completed", False),
        "claude_exit_code": metadata.get("claude_exit_code"),
        "patch_bytes": metadata.get("patch_bytes", 0),
        "subagent_mode": metadata.get("subagent_mode"),
        "init_tools": init_tools,
        "init_agents": init_agents,
        "num_turns": (result_event or {}).get("num_turns", 0),
        "total_cost_usd": (result_event or {}).get("total_cost_usd", 0.0),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
        "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
        "model_usage": model_usage,
        "tool_counts": tool_counts,
        "subagent_tool_uses": subagent_tool_uses,
        **subagent_usage,
        "web_tool_uses": web_tool_uses,
        "web_search_requests": web_search_requests,
        "web_fetch_requests": web_fetch_requests,
        **session_summary,
    }


def summarize_run(run_dir: Path) -> dict[str, Any]:
    instances_dir = run_dir / "instances"
    instance_summaries = [
        summarize_instance(path)
        for path in sorted(instances_dir.iterdir())
        if (path / "metadata.json").exists() and (path / "trajectory.jsonl").exists()
    ]
    report_path = run_dir / "evaluation_report.json"
    report = load_json(report_path) if report_path.exists() else {}
    totals = {
        "run_dir": str(run_dir),
        "instances": len(instance_summaries),
        "completed": sum(1 for item in instance_summaries if item["completed"]),
        "resolved": len(report.get("resolved_ids", [])),
        "unresolved": len(report.get("unresolved_ids", [])),
        "errors": len(report.get("error_ids", [])),
        "empty_patch": len(report.get("empty_patch_ids", [])),
        "total_cost_usd": sum(item["total_cost_usd"] for item in instance_summaries),
        "input_tokens": sum(item["input_tokens"] for item in instance_summaries),
        "output_tokens": sum(item["output_tokens"] for item in instance_summaries),
        "cache_creation_input_tokens": sum(
            item["cache_creation_input_tokens"] for item in instance_summaries
        ),
        "cache_read_input_tokens": sum(
            item["cache_read_input_tokens"] for item in instance_summaries
        ),
        "subagent_tool_uses": sum(
            item["subagent_tool_uses"] for item in instance_summaries
        ),
        "subagent_tokens": sum(item["subagent_tokens"] for item in instance_summaries),
        "subagent_reported_tool_uses": sum(
            item["subagent_reported_tool_uses"] for item in instance_summaries
        ),
        "subagent_duration_ms": sum(
            item["subagent_duration_ms"] for item in instance_summaries
        ),
        "web_tool_uses": sum(item["web_tool_uses"] for item in instance_summaries),
        "web_search_requests": sum(
            item["web_search_requests"] for item in instance_summaries
        ),
        "web_fetch_requests": sum(
            item["web_fetch_requests"] for item in instance_summaries
        ),
        "session_file_count": sum(
            item["session_file_count"] for item in instance_summaries
        ),
        "subagent_session_files": sum(
            item["subagent_session_files"] for item in instance_summaries
        ),
        "sidechain_records": sum(
            item["sidechain_records"] for item in instance_summaries
        ),
    }
    return {"totals": totals, "instances": instance_summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and compare trace runs.")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    summaries = [summarize_run(path) for path in args.run_dirs]
    payload = {"runs": summaries}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
