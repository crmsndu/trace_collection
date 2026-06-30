from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import os
import posixpath
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import docker
import docker.errors
from docker.models.containers import Container
from docker.models.networks import Network
from docker.types import DeviceRequest

from .run import (
    AGENT_CLAUDE_BIN,
    AGENT_HOME,
    AGENT_USER,
    DEFAULT_CLAUDE_VERSION,
    DEFAULT_MODEL,
    DOCKER_USER,
    copy_archive_from_container,
    copy_text_to_container,
    docker_build,
    ensure_dir,
    ensure_network,
    ensure_proxy_image,
    exec_stream_to_file,
    read_file_from_container,
    slug,
    start_proxy,
    write_json,
)


BROWSECOMP_CONTAINER_ROOT = PurePosixPath("/opt/BrowseComp-Plus")
WORKDIR = "/workspace"
HF_HOME_CONTAINER = "/cache/huggingface"
RETRIEVER_PORT = 8000
DEFAULT_BASE_IMAGE = "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime"
DEFAULT_INDEX_PATH = "indexes/qwen3-embedding-8b/corpus.shard*.pkl"
DEFAULT_RETRIEVER_MODEL = "Qwen/Qwen3-Embedding-8B"
DEFAULT_OUTPUT_DIR = Path("runs/browsecomp-plus/claude-code-opus48-qwen3-8b")
SUBAGENT_NAME = "browsecomp-researcher"


def default_hf_home() -> Path:
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser()
    return Path.home() / ".cache" / "huggingface"

QUERY_TEMPLATE = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search and get_document tools provided. Please perform reasoning and use the tools step by step, in an interleaved manner. You may use the search and get_document tools multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

QUERY_TEMPLATE_NO_GET_DOCUMENT = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search tool provided. Please perform reasoning and use the tool step by step, in an interleaved manner. You may use the search tool multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

SUBAGENT_INSTRUCTIONS = {
    "encourage": (
        f"\n\nSubagent profile: The run-local {SUBAGENT_NAME} subagent is "
        "available. Your first tool call must be a delegation to that subagent, "
        "before any direct search call. Ask it to perform query decomposition "
        "and an independent evidence-gathering pass using only the BrowseComp MCP "
        "search tools exposed in this benchmark. After the subagent returns, "
        "synthesize and verify the answer in the main conversation. If later "
        "searches expose conflicting candidates, missing criteria, or unresolved "
        "uncertainty, delegate another focused pass to the same subagent. Before "
        "the final answer, use a subagent verification pass when the evidence is "
        "not yet fully cross-checked."
    ),
    "disable": (
        "\n\nSubagent profile: Do not use subagents. Solve the task entirely in "
        "the main Claude Code conversation."
    ),
}

DENIED_BUILTIN_TOOLS = [
    "Bash",
    "Edit",
    "Read",
    "Write",
    "MultiEdit",
    "Glob",
    "Grep",
    "LS",
    "WebFetch",
    "WebSearch",
    "TodoWrite",
    "NotebookRead",
    "NotebookEdit",
    "ListMcpResourcesTool",
    "ReadMcpResourceDirTool",
    "ReadMcpResourceTool",
]
SUBAGENT_TOOLS = ["Agent", "Task"]


@dataclass(frozen=True)
class Query:
    query_id: str
    query: str


@dataclass
class QueryResult:
    query_id: str
    completed: bool
    claude_exit_code: int | None
    status: str
    result_path: str
    trajectory_path: str
    metadata_path: str
    error: str | None = None


def _has_glob(value: str) -> bool:
    return any(ch in value for ch in "*?[")


def _first_glob_parent(pattern: str) -> Path:
    path = Path(pattern)
    parts = path.parts
    fixed_parts: list[str] = []
    for part in parts:
        if _has_glob(part):
            break
        fixed_parts.append(part)
    if not fixed_parts:
        return Path(".").resolve()
    fixed = Path(*fixed_parts)
    if not _has_glob(pattern) and fixed.suffix:
        return fixed.parent
    return fixed


def resolve_index_pattern(
    browsecomp_path: Path,
    index_path: str,
) -> tuple[str, str, dict[str, dict[str, str]]]:
    """Return host glob, container glob, and extra Docker volumes for the index."""
    raw = Path(index_path)
    if not raw.is_absolute():
        host_pattern = str((browsecomp_path / raw).resolve())
        container_pattern = str(BROWSECOMP_CONTAINER_ROOT / raw.as_posix())
        return host_pattern, container_pattern, {}

    host_pattern = str(raw)
    fixed_root = _first_glob_parent(host_pattern).resolve()
    if not fixed_root.exists():
        raise FileNotFoundError(f"Index path root does not exist: {fixed_root}")
    rel_pattern = os.path.relpath(host_pattern, str(fixed_root))
    container_root = PurePosixPath("/browsecomp-index")
    container_pattern = posixpath.join(str(container_root), rel_pattern)
    volumes = {str(fixed_root): {"bind": str(container_root), "mode": "ro"}}
    return host_pattern, container_pattern, volumes


def load_queries(query_file: Path) -> list[Query]:
    if not query_file.is_file():
        raise FileNotFoundError(f"BrowseComp-Plus query file not found: {query_file}")
    suffix = query_file.suffix.lower()
    queries: list[Query] = []
    if suffix == ".tsv":
        with query_file.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                if len(row) < 2:
                    raise ValueError(f"Malformed TSV row in {query_file}: {row!r}")
                queries.append(Query(query_id=row[0].strip(), query=row[1].strip()))
    elif suffix == ".jsonl":
        with query_file.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                queries.append(
                    Query(
                        query_id=str(row["query_id"]).strip(),
                        query=str(row["query"]).strip(),
                    )
                )
    else:
        raise ValueError(f"Unsupported query file type: {query_file}")
    return [query for query in queries if query.query_id and query.query]


def default_query_file(browsecomp_path: Path) -> Path:
    candidates = [
        browsecomp_path / "topics-qrels" / "queries.tsv",
        browsecomp_path / "data" / "browsecomp_plus_decrypted.jsonl",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "No BrowseComp-Plus query file found. Generate one with:\n"
        "  cd ../BrowseComp-Plus && python scripts_build_index/decrypt_dataset.py "
        "--output data/browsecomp_plus_decrypted.jsonl "
        "--generate-tsv topics-qrels/queries.tsv"
    )


def select_queries(
    queries: list[Query],
    query_ids: list[str] | None,
    limit: int | None,
) -> list[Query]:
    if query_ids:
        wanted = set(query_ids)
        selected = [query for query in queries if query.query_id in wanted]
        missing = sorted(wanted - {query.query_id for query in selected})
        if missing:
            raise ValueError(f"Query ids not found in query file: {', '.join(missing)}")
    else:
        selected = list(queries)
    if limit is not None:
        selected = selected[:limit]
    return selected


def browsecomp_image_name(claude_version: str, base_image: str) -> str:
    return (
        "trace-collection/claude-browsecomp-plus-"
        f"{slug(claude_version)}-{slug(base_image, 48)}:latest"
    )


def ensure_browsecomp_image(
    client: docker.DockerClient,
    *,
    image_name: str | None,
    claude_version: str,
    base_image: str,
    build_root: Path,
    force_rebuild: bool,
) -> str:
    if image_name:
        client.images.get(image_name)
        return image_name

    image = browsecomp_image_name(claude_version, base_image)
    try:
        client.images.get(image)
        if not force_rebuild:
            return image
    except docker.errors.ImageNotFound:
        pass

    build_dir = ensure_dir(build_root / "browsecomp_image")
    dockerfile = f"""FROM {base_image}

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/opt/venv/bin:/root/.local/bin:$PATH"

RUN apt-get update \\
    && apt-get install -y --no-install-recommends curl ca-certificates git build-essential \\
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv --system-site-packages /opt/venv \\
    && /opt/venv/bin/python -m pip install --upgrade pip setuptools wheel \\
    && /opt/venv/bin/pip install \\
        "accelerate>=1.9.0" \\
        "datasets==4.0.0" \\
        "faiss-cpu>=1.11.0.post1" \\
        "fastmcp==2.9.2" \\
        "peft==0.16.0" \\
        "pydantic==2.9.2" \\
        "pydantic-core==2.23.4" \\
        "pydantic-settings==2.10.1" \\
        "python-dotenv>=1.1.1" \\
        "qwen-omni-utils==0.0.8" \\
        "tevatron @ git+https://github.com/texttron/tevatron.git@main" \\
        "tqdm>=4.67.1" \\
        "torchvision>=0.22,<0.23" \\
        "transformers==4.53.2" \\
    && /opt/venv/bin/python - <<'PY'
import importlib.util
import subprocess
import sys
if importlib.util.find_spec("torch") is None:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "torch",
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
    ])
PY

RUN curl -fsSL https://claude.ai/install.sh | bash -s {claude_version} \\
    && /root/.local/bin/claude --version \\
    && useradd -m -s /bin/bash {AGENT_USER} \\
    && mkdir -p {WORKDIR} {HF_HOME_CONTAINER} \\
    && cp "$(readlink -f /root/.local/bin/claude)" {AGENT_CLAUDE_BIN} \\
    && chmod 755 {AGENT_CLAUDE_BIN} \\
    && chown -R {AGENT_USER}:{AGENT_USER} {AGENT_HOME} {WORKDIR} {HF_HOME_CONTAINER} \\
    && rm -rf {AGENT_HOME}/.claude {AGENT_HOME}/.claude.json

ENV DISABLE_UPDATES=1 \\
    DISABLE_AUTOUPDATER=1 \\
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \\
    DISABLE_TELEMETRY=1 \\
    DO_NOT_TRACK=1 \\
    DISABLE_ERROR_REPORTING=1 \\
    DISABLE_FEEDBACK_COMMAND=1 \\
    CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1 \\
    CLAUDE_CODE_DISABLE_POLICY_SKILLS=1 \\
    PYTHONUNBUFFERED=1 \\
    TOKENIZERS_PARALLELISM=false
"""
    docker_build(
        client,
        image,
        dockerfile,
        build_dir,
        platform="linux/x86_64",
        log_path=build_dir / "build.log",
    )
    return image


def device_requests(gpus: str) -> list[DeviceRequest] | None:
    if gpus in {"", "none"}:
        return None
    if gpus == "all":
        return [DeviceRequest(count=-1, capabilities=[["gpu"]])]
    return [DeviceRequest(device_ids=gpus.split(","), capabilities=[["gpu"]])]


def runtime_env(
    *,
    offline_hf: bool,
    no_proxy_hosts: list[str] | tuple[str, ...] = (),
    use_proxy: bool = True,
) -> dict[str, str]:
    no_proxy = ["localhost", "127.0.0.1", "::1", "proxy", "retriever"]
    no_proxy.extend(host for host in no_proxy_hosts if host)
    env = {
        "HOME": AGENT_HOME,
        "PATH": "/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "NO_PROXY": ",".join(dict.fromkeys(no_proxy)),
        "HF_HOME": HF_HOME_CONTAINER,
        "HF_DATASETS_CACHE": f"{HF_HOME_CONTAINER}/datasets",
        "TOKENIZERS_PARALLELISM": "false",
        "DISABLE_UPDATES": "1",
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_FEEDBACK_COMMAND": "1",
        "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1",
        "CLAUDE_CODE_DISABLE_POLICY_SKILLS": "1",
        "API_TIMEOUT_MS": "1200000",
    }
    if use_proxy:
        env["HTTP_PROXY"] = "http://proxy:8080"
        env["HTTPS_PROXY"] = "http://proxy:8080"
    if offline_hf:
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
    return env


def start_retriever(
    *,
    client: docker.DockerClient,
    network: Network,
    image_name: str,
    run_id: str,
    browsecomp_path: Path,
    hf_home: Path,
    index_container_pattern: str,
    extra_volumes: dict[str, dict[str, str]],
    retriever_model: str,
    k: int,
    snippet_max_tokens: int,
    include_get_document: bool,
    offline_hf: bool,
    gpus: str,
) -> tuple[Container, str]:
    name = f"trace-browsecomp-retriever-{slug(run_id, 64)}"
    try:
        old = client.containers.get(name)
        old.remove(force=True)
    except docker.errors.NotFound:
        pass

    volumes = {
        str(browsecomp_path): {"bind": str(BROWSECOMP_CONTAINER_ROOT), "mode": "ro"},
        str(hf_home): {"bind": HF_HOME_CONTAINER, "mode": "rw"},
        **extra_volumes,
    }
    cmd = [
        "/opt/venv/bin/python",
        str(BROWSECOMP_CONTAINER_ROOT / "searcher" / "mcp_server.py"),
        "--searcher-type",
        "faiss",
        "--index-path",
        index_container_pattern,
        "--model-name",
        retriever_model,
        "--normalize",
        "--transport",
        "streamable-http",
        "--port",
        str(RETRIEVER_PORT),
        "--k",
        str(k),
        "--snippet-max-tokens",
        str(snippet_max_tokens),
    ]
    if include_get_document:
        cmd.append("--get-document")

    retriever = client.containers.create(
        image=image_name,
        name=name,
        user=DOCKER_USER,
        detach=True,
        command=cmd,
        network=network.name,
        environment=runtime_env(offline_hf=offline_hf),
        volumes=volumes,
        device_requests=device_requests(gpus),
        working_dir=str(BROWSECOMP_CONTAINER_ROOT),
    )
    retriever.start()
    mcp_url = f"http://{name}:{RETRIEVER_PORT}/mcp"
    return retriever, mcp_url


def wait_for_retriever(container: Container, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        container.reload()
        if container.status == "exited":
            logs = container.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
            raise RuntimeError(f"Retriever container exited during startup:\n{logs[-4000:]}")
        logs = container.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
        if "MCP server started" in logs or "Uvicorn running" in logs:
            time.sleep(2.0)
            return
        time.sleep(5.0)
    logs = container.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
    raise TimeoutError(
        f"Retriever did not report readiness within {timeout_seconds}s. "
        f"Recent logs:\n{logs[-4000:]}"
    )


def create_agent_container(
    *,
    client: docker.DockerClient,
    image_name: str,
    network_name: str | None,
    query_id: str,
    run_id: str,
    no_proxy_hosts: list[str],
    agent_network: str,
    use_proxy: bool,
) -> Container:
    name = f"trace-browsecomp-agent-{slug(query_id, 56)}-{slug(run_id, 40)}"
    try:
        old = client.containers.get(name)
        old.remove(force=True)
    except docker.errors.NotFound:
        pass
    kwargs: dict[str, Any] = {
        "image": image_name,
        "name": name,
        "user": AGENT_USER,
        "detach": True,
        "command": "tail -f /dev/null",
        "environment": runtime_env(
            offline_hf=True,
            no_proxy_hosts=no_proxy_hosts,
            use_proxy=use_proxy,
        ),
        "working_dir": WORKDIR,
    }
    if agent_network == "host":
        kwargs["network_mode"] = "host"
    else:
        kwargs["network"] = network_name
    return client.containers.create(**kwargs)


def make_prompt(
    query: Query,
    include_get_document: bool,
    subagent_mode: str,
) -> str:
    template = QUERY_TEMPLATE if include_get_document else QUERY_TEMPLATE_NO_GET_DOCUMENT
    return template.format(Question=query.query) + SUBAGENT_INSTRUCTIONS[subagent_mode]


def mcp_config(mcp_url: str) -> dict[str, Any]:
    return {
        "mcpServers": {
            "browsecomp": {
                "type": "http",
                "url": mcp_url,
                "alwaysLoad": True,
                "timeout": 600000,
            }
        }
    }


def mcp_tool_names(include_get_document: bool) -> list[str]:
    tools = ["mcp__browsecomp__search"]
    if include_get_document:
        tools.append("mcp__browsecomp__get_document")
    return tools


def agent_config(
    *,
    include_get_document: bool,
    model: str,
    effort: str,
    max_turns: int,
) -> dict[str, Any]:
    tools = mcp_tool_names(include_get_document)
    return {
        SUBAGENT_NAME: {
            "description": (
                "BrowseComp-Plus research agent. Use first for query "
                "decomposition and evidence gathering with the BrowseComp MCP "
                "search tools."
            ),
            "prompt": (
                "You are a BrowseComp-Plus research subagent. Use only the "
                "BrowseComp MCP tools listed in your tool allowlist. Do not use "
                "filesystem, shell, web, package, memory, skill, or nested "
                "subagent tools. Decompose the question, run focused searches, "
                "compare evidence, and return a concise summary with docids and "
                "the most likely exact answer. When asked for a verification "
                "pass, look specifically for contradictions, missing criteria, "
                "and stronger evidence for or against the current candidate."
            ),
            "tools": tools,
            "permissionMode": "dontAsk",
            "model": model,
            "effort": effort,
            "maxTurns": max(1, min(max_turns, 60)),
            "background": False,
        }
    }


def settings_config(
    *,
    include_get_document: bool,
    subagent_mode: str,
) -> dict[str, Any]:
    allow = mcp_tool_names(include_get_document)
    deny = list(DENIED_BUILTIN_TOOLS)
    if subagent_mode == "encourage":
        # The Agent(...) rule auto-approves only the run-local MCP-only subagent.
        # Built-in subagents are also removed with CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS.
        allow.extend(
            [
                "Agent",
                "Task",
                f"Agent({SUBAGENT_NAME})",
                f"Task({SUBAGENT_NAME})",
            ]
        )
    else:
        deny.extend(SUBAGENT_TOOLS)
    return {"permissions": {"allow": allow, "deny": deny}}


def normalize_tool_name(name: str | None) -> str:
    if not name:
        return ""
    if name.startswith("mcp__"):
        return name.rsplit("__", 1)[-1]
    return name


def stringify_tool_output(content: Any, tool_use_result: Any = None) -> str:
    if isinstance(tool_use_result, list) and all(
        isinstance(item, dict) and item.get("type") == "text" and "text" in item
        for item in tool_use_result
    ):
        return "\n".join(str(item["text"]) for item in tool_use_result)
    if isinstance(tool_use_result, (dict, list)):
        return json.dumps(tool_use_result, ensure_ascii=False)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(json.dumps(item, ensure_ascii=False, default=str))
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False, default=str)


def extract_retrieved_docids(result: list[dict[str, Any]]) -> list[str]:
    docids: set[str] = set()

    def add_docids(value: Any) -> None:
        if isinstance(value, dict):
            if "docid" in value:
                docids.add(str(value["docid"]))
            for nested in value.values():
                add_docids(nested)
        elif isinstance(value, list):
            for nested in value:
                add_docids(nested)
        elif isinstance(value, str):
            for match in re.findall(r'"docid"\s*:\s*"([^"]+)"', value):
                docids.add(str(match))
            for match in re.findall(r'"docid"\s*:\s*(\d+)', value):
                docids.add(str(match))
            try:
                add_docids(json.loads(value))
            except Exception:
                pass

    for item in result:
        if item.get("type") != "tool_call":
            continue
        tool_name = str(item.get("tool_name") or "")
        if "search" not in tool_name.lower() and "retrieval" not in tool_name.lower():
            continue
        output = item.get("output")
        parsed: Any = None
        if isinstance(output, str):
            try:
                parsed = json.loads(output)
            except Exception:
                parsed = None
        elif isinstance(output, list):
            parsed = output
        if isinstance(parsed, list):
            add_docids(parsed)
        else:
            add_docids(output)
    return sorted(docids)


def normalize_trajectory(
    trajectory_path: Path,
    *,
    query_id: str,
    model: str,
    subagent_mode: str,
    max_turns: int,
    max_agent_seconds: int,
    claude_exit_code: int | None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    tool_counts: dict[str, int] = {}
    pending_calls: dict[str, dict[str, Any]] = {}
    result_event: dict[str, Any] | None = None
    init_event: dict[str, Any] | None = None

    if trajectory_path.exists():
        with trajectory_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "system" and event.get("subtype") == "init":
                    init_event = event
                if event.get("type") == "result":
                    result_event = event
                    continue
                message = event.get("message") or {}
                for block in message.get("content") or []:
                    btype = block.get("type")
                    if btype == "tool_use":
                        raw_name = block.get("name")
                        name = normalize_tool_name(raw_name)
                        entry = {
                            "type": "tool_call",
                            "tool_name": name,
                            "arguments": block.get("input"),
                            "output": None,
                        }
                        call_id = block.get("id")
                        if call_id:
                            pending_calls[call_id] = entry
                        results.append(entry)
                        if name:
                            tool_counts[name] = tool_counts.get(name, 0) + 1
                    elif btype == "tool_result":
                        call_id = block.get("tool_use_id")
                        output = stringify_tool_output(
                            block.get("content"), event.get("tool_use_result")
                        )
                        entry = pending_calls.get(call_id or "")
                        if entry is not None:
                            entry["output"] = output
                        else:
                            results.append(
                                {
                                    "type": "tool_call",
                                    "tool_name": None,
                                    "arguments": None,
                                    "output": output,
                                }
                            )
                    elif btype == "thinking":
                        text = block.get("thinking")
                        if text:
                            results.append(
                                {
                                    "type": "reasoning",
                                    "tool_name": None,
                                    "arguments": None,
                                    "output": [text],
                                }
                            )
                    elif btype == "text":
                        text = block.get("text") or ""
                        if text:
                            results.append(
                                {
                                    "type": "output_text",
                                    "tool_name": None,
                                    "arguments": None,
                                    "output": text,
                                }
                            )

    final_text = (result_event or {}).get("result") or ""
    if final_text and (
        not results
        or results[-1].get("type") != "output_text"
        or results[-1].get("output") != final_text
    ):
        results.append(
            {
                "type": "output_text",
                "tool_name": None,
                "arguments": None,
                "output": final_text,
            }
        )

    stop_reason = (result_event or {}).get("stop_reason")
    terminal_reason = (result_event or {}).get("terminal_reason")
    if claude_exit_code == 0 and stop_reason == "end_turn":
        status = "completed"
    elif claude_exit_code == 124:
        status = "timeout"
    else:
        status = terminal_reason or stop_reason or f"exit_{claude_exit_code}"

    usage = (result_event or {}).get("usage") or {}
    input_tokens = usage.get("input_tokens")
    cache_create = usage.get("cache_creation_input_tokens", 0) or 0
    cache_read = usage.get("cache_read_input_tokens", 0) or 0
    output_tokens = usage.get("output_tokens")
    total_tokens = (input_tokens or 0) + (output_tokens or 0)

    return {
        "metadata": {
            "model": (result_event or {}).get("model") or model,
            "max_turns": max_turns,
            "max_agent_seconds": max_agent_seconds,
            "claude_exit_code": claude_exit_code,
            "claude_code_version": (init_event or {}).get("claude_code_version"),
            "init_tools": (init_event or {}).get("tools"),
            "init_agents": (init_event or {}).get("agents"),
            "mcp_servers": (init_event or {}).get("mcp_servers"),
            "subagent_mode": subagent_mode,
        },
        "query_id": query_id,
        "tool_call_counts": tool_counts,
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_cached": (cache_create + cache_read) or None,
            "output_tokens": output_tokens,
            "included_reasoning_tokens": None,
            "total_tokens": total_tokens,
        },
        "status": status,
        "retrieved_docids": extract_retrieved_docids(results),
        "result": results,
    }


def result_filename(query_id: str) -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{ts}_{slug(query_id, 80)}.json"


def completed_query_ids(output_dir: Path) -> set[str]:
    processed: set[str] = set()
    for path in output_dir.glob("run_*.json"):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        query_id = data.get("query_id")
        if query_id and data.get("status") == "completed":
            processed.add(str(query_id))
    return processed


def archive_incomplete_results(output_dir: Path, queries: list[Query]) -> None:
    query_ids = {query.query_id for query in queries}
    stale_dir = output_dir / "trace_metadata" / "stale_results"
    for path in sorted(output_dir.glob("run_*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        query_id = str(data.get("query_id") or "")
        if query_id not in query_ids or data.get("status") == "completed":
            continue
        ensure_dir(stale_dir)
        target = stale_dir / path.name
        suffix = 1
        while target.exists():
            target = stale_dir / f"{path.stem}.{suffix}{path.suffix}"
            suffix += 1
        path.replace(target)


def run_one_query(
    *,
    client: docker.DockerClient,
    query: Query,
    image_name: str,
    network_name: str | None,
    output_dir: Path,
    run_id: str,
    model: str,
    claude_version: str,
    effort: str,
    max_agent_seconds: int,
    max_turns: int,
    max_budget_usd: float | None,
    include_get_document: bool,
    subagent_mode: str,
    mcp_url: str,
    agent_network: str,
    use_proxy: bool,
) -> QueryResult:
    trace_dir = ensure_dir(output_dir / "traces" / query.query_id)
    trajectory_path = trace_dir / "trajectory.jsonl"
    metadata_path = trace_dir / "metadata.json"
    prompt_path = trace_dir / "prompt.md"
    debug_path = trace_dir / "claude-debug.log"
    mcp_config_path = trace_dir / "mcp_config.json"
    settings_path = trace_dir / "settings.json"
    agents_path = trace_dir / "agents.json"
    prompt = make_prompt(query, include_get_document, subagent_mode)
    config = mcp_config(mcp_url)
    settings = settings_config(
        include_get_document=include_get_document,
        subagent_mode=subagent_mode,
    )
    agents = (
        agent_config(
            include_get_document=include_get_document,
            model=model,
            effort=effort,
            max_turns=max_turns,
        )
        if subagent_mode == "encourage"
        else None
    )
    prompt_path.write_text(prompt)
    write_json(mcp_config_path, config)
    write_json(settings_path, settings)
    if agents is not None:
        write_json(agents_path, agents)

    container: Container | None = None
    metadata: dict[str, Any] = {
        "query_id": query.query_id,
        "run_id": run_id,
        "model": model,
        "claude_version": claude_version,
        "image_name": image_name,
        "mcp_url": mcp_url,
        "subagent_mode": subagent_mode,
        "max_agent_seconds": max_agent_seconds,
        "max_turns": max_turns,
        "started_at": time.time(),
    }
    try:
        mcp_host = urlsplit(mcp_url).hostname or ""
        container = create_agent_container(
            client=client,
            image_name=image_name,
            network_name=network_name,
            query_id=query.query_id,
            run_id=run_id,
            no_proxy_hosts=[mcp_host],
            agent_network=agent_network,
            use_proxy=use_proxy,
        )
        container.start()
        copy_text_to_container(container, json.dumps(config), PurePosixPath("/tmp/mcp_config.json"))
        copy_text_to_container(container, json.dumps(settings), PurePosixPath("/tmp/settings.json"))
        container.exec_run(["chmod", "0644", "/tmp/mcp_config.json"], user=DOCKER_USER)
        container.exec_run(["chmod", "0644", "/tmp/settings.json"], user=DOCKER_USER)
        if agents is not None:
            copy_text_to_container(container, json.dumps(agents), PurePosixPath("/tmp/agents.json"))
            container.exec_run(["chmod", "0644", "/tmp/agents.json"], user=DOCKER_USER)

        cmd = [
            "timeout",
            "--signal=TERM",
            str(max_agent_seconds),
            AGENT_CLAUDE_BIN,
            "-p",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--mcp-config",
            "/tmp/mcp_config.json",
            "--settings",
            "/tmp/settings.json",
            "--permission-mode",
            "dontAsk",
            "--model",
            model,
            "--effort",
            effort,
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            str(max_turns),
            "--debug-file",
            "/tmp/claude-debug.log",
        ]
        cli_tools = mcp_tool_names(include_get_document)
        if subagent_mode == "encourage":
            cli_tools.append("Task")
        cmd.extend(["--tools", ",".join(cli_tools)])
        if agents is not None:
            cmd.extend(["--agents", json.dumps(agents, separators=(",", ":"))])
        if max_budget_usd is not None:
            cmd.extend(["--max-budget-usd", str(max_budget_usd)])
        cmd.append(prompt)

        env = runtime_env(
            offline_hf=True,
            no_proxy_hosts=[mcp_host],
            use_proxy=use_proxy,
        )
        env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
        env["CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS"] = "1"
        env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"

        exit_code = exec_stream_to_file(
            container,
            cmd,
            trajectory_path,
            env,
            workdir=WORKDIR,
            user=AGENT_USER,
        )
        debug_bytes = read_file_from_container(container, "/tmp/claude-debug.log")
        if debug_bytes is not None:
            debug_path.write_bytes(debug_bytes)
        session_archive_path = trace_dir / "claude-session.tar"
        session_copied = copy_archive_from_container(
            container, f"{AGENT_HOME}/.claude", session_archive_path
        )

        normalized = normalize_trajectory(
            trajectory_path,
            query_id=query.query_id,
            model=model,
            subagent_mode=subagent_mode,
            max_turns=max_turns,
            max_agent_seconds=max_agent_seconds,
            claude_exit_code=exit_code,
        )
        result_path = output_dir / result_filename(query.query_id)
        write_json(result_path, normalized)
        metadata.update(
            {
                "completed": normalized["status"] == "completed",
                "claude_exit_code": exit_code,
                "status": normalized["status"],
                "result_path": str(result_path),
                "trajectory_path": str(trajectory_path),
                "claude_session_archive": str(session_archive_path)
                if session_copied
                else None,
                "ended_at": time.time(),
            }
        )
        write_json(metadata_path, metadata)
        return QueryResult(
            query_id=query.query_id,
            completed=normalized["status"] == "completed",
            claude_exit_code=exit_code,
            status=normalized["status"],
            result_path=str(result_path),
            trajectory_path=str(trajectory_path),
            metadata_path=str(metadata_path),
        )
    except Exception as exc:
        result_path = output_dir / result_filename(query.query_id)
        fallback = {
            "metadata": {
                "model": model,
                "subagent_mode": subagent_mode,
                "max_turns": max_turns,
                "max_agent_seconds": max_agent_seconds,
                "claude_exit_code": None,
                "error": str(exc),
            },
            "query_id": query.query_id,
            "tool_call_counts": {},
            "usage": {
                "input_tokens": None,
                "input_tokens_cached": None,
                "output_tokens": None,
                "included_reasoning_tokens": None,
                "total_tokens": 0,
            },
            "status": "error",
            "retrieved_docids": [],
            "result": [],
        }
        write_json(result_path, fallback)
        metadata.update(
            {
                "completed": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "result_path": str(result_path),
                "ended_at": time.time(),
            }
        )
        write_json(metadata_path, metadata)
        return QueryResult(
            query_id=query.query_id,
            completed=False,
            claude_exit_code=None,
            status="error",
            result_path=str(result_path),
            trajectory_path=str(trajectory_path),
            metadata_path=str(metadata_path),
            error=str(exc),
        )
    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except Exception:
                pass


def collect_results(
    *,
    client: docker.DockerClient,
    queries: list[Query],
    image_name: str,
    network_name: str | None,
    output_dir: Path,
    run_id: str,
    model: str,
    claude_version: str,
    effort: str,
    max_agent_seconds: int,
    max_turns: int,
    max_budget_usd: float | None,
    include_get_document: bool,
    subagent_mode: str,
    mcp_url: str,
    max_workers: int,
    agent_network: str,
    use_proxy: bool,
) -> list[QueryResult]:
    results_by_id: dict[str, QueryResult] = {}

    def run_payload(query: Query) -> QueryResult:
        print(f"[browsecomp] running Claude Code on query {query.query_id}", flush=True)
        result = run_one_query(
            client=client,
            query=query,
            image_name=image_name,
            network_name=network_name,
            output_dir=output_dir,
            run_id=run_id,
            model=model,
            claude_version=claude_version,
            effort=effort,
            max_agent_seconds=max_agent_seconds,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            include_get_document=include_get_document,
            subagent_mode=subagent_mode,
            mcp_url=mcp_url,
            agent_network=agent_network,
            use_proxy=use_proxy,
        )
        print(
            f"[browsecomp] {query.query_id}: status={result.status} exit={result.claude_exit_code}",
            flush=True,
        )
        return result

    if max_workers <= 1:
        for query in queries:
            result = run_payload(query)
            results_by_id[result.query_id] = result
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_id = {
                executor.submit(run_payload, query): query.query_id for query in queries
            }
            for future in as_completed(future_to_id):
                query_id = future_to_id[future]
                try:
                    result = future.result()
                except Exception as exc:
                    trace_dir = ensure_dir(output_dir / "traces" / query_id)
                    metadata_path = trace_dir / "metadata.json"
                    metadata = {
                        "query_id": query_id,
                        "completed": False,
                        "status": "error",
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                        "ended_at": time.time(),
                    }
                    write_json(metadata_path, metadata)
                    result = QueryResult(
                        query_id=query_id,
                        completed=False,
                        claude_exit_code=None,
                        status="error",
                        result_path="",
                        trajectory_path=str(trace_dir / "trajectory.jsonl"),
                        metadata_path=str(metadata_path),
                        error=str(exc),
                    )
                    print(f"[browsecomp] {query_id}: error={exc}", flush=True)
                results_by_id[result.query_id] = result

    return [results_by_id[query.query_id] for query in queries]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect Claude Code trajectories on BrowseComp-Plus with a Qwen3-8B retriever."
    )
    parser.add_argument("--browsecomp-path", type=Path, default=Path("../BrowseComp-Plus"))
    parser.add_argument("--query-file", type=Path, default=None)
    parser.add_argument("--query-ids", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-id", default=f"browsecomp-claude-opus48-{int(time.time())}")
    parser.add_argument("--claude-version", default=DEFAULT_CLAUDE_VERSION)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-agent-seconds", type=int, default=7200)
    parser.add_argument("--max-turns", type=int, default=120)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument(
        "--subagent-mode",
        choices=["encourage", "disable"],
        default="disable",
        help=(
            "'encourage' exposes a run-local MCP-only subagent and asks Claude "
            "Code to use it; 'disable' removes subagent tools."
        ),
    )
    parser.add_argument("--image", default=None, help="Use an existing Docker image instead of building one.")
    parser.add_argument("--docker-base-image", default=DEFAULT_BASE_IMAGE)
    parser.add_argument("--force-rebuild-image", action="store_true")
    parser.add_argument("--index-path", default=DEFAULT_INDEX_PATH)
    parser.add_argument("--retriever-model", default=DEFAULT_RETRIEVER_MODEL)
    parser.add_argument(
        "--mcp-url",
        default=None,
        help=(
            "Use an already running BrowseComp-Plus MCP server instead of "
            "starting a retriever container."
        ),
    )
    parser.add_argument(
        "--agent-network",
        choices=["auto", "internal", "host"],
        default="auto",
        help=(
            "Network mode for Claude Code query containers. 'auto' uses host "
            "networking for localhost --mcp-url values and internal networking "
            "otherwise."
        ),
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--snippet-max-tokens", type=int, default=512)
    parser.add_argument("--include-get-document", action="store_true")
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=None,
        help=(
            "Hugging Face cache to mount into a managed retriever container. "
            "Defaults to HF_HOME when set; otherwise uses the standard "
            "~/.cache/huggingface location."
        ),
    )
    parser.add_argument("--gpus", default="all", help="'all', 'none', or comma-separated GPU ids.")
    parser.add_argument("--allow-runtime-hf-downloads", action="store_true")
    parser.add_argument("--retriever-startup-timeout", type=int, default=1800)
    parser.add_argument("--allowed-host", action="append", default=["api.anthropic.com"])
    parser.add_argument("--keep-containers", action="store_true")
    parser.add_argument("--rerun-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "ANTHROPIC_API_KEY" not in os.environ or not os.environ["ANTHROPIC_API_KEY"]:
        raise RuntimeError("ANTHROPIC_API_KEY must be set in the current environment.")

    browsecomp_path = args.browsecomp_path.resolve()
    if not (browsecomp_path / "searcher" / "mcp_server.py").is_file():
        raise FileNotFoundError(f"BrowseComp-Plus checkout not found at {browsecomp_path}")
    if args.query_file:
        if args.query_file.is_absolute():
            query_file = args.query_file.resolve()
        elif args.query_file.exists():
            query_file = args.query_file.resolve()
        else:
            query_file = (browsecomp_path / args.query_file).resolve()
    else:
        query_file = default_query_file(browsecomp_path)

    host_index_pattern = None
    container_index_pattern = None
    index_volumes: dict[str, dict[str, str]] = {}
    index_matches: list[str] = []
    if not args.mcp_url:
        host_index_pattern, container_index_pattern, index_volumes = resolve_index_pattern(
            browsecomp_path, args.index_path
        )
        index_matches = glob.glob(host_index_pattern)
        if not index_matches:
            raise FileNotFoundError(
                "No Qwen3 index shards matched "
                f"{host_index_pattern!r}. Download/build the BrowseComp-Plus "
                "qwen3-embedding-8b index first."
            )

    hf_home = (args.hf_home.expanduser() if args.hf_home else default_hf_home()).resolve()
    ensure_dir(hf_home)
    ensure_dir(hf_home / "datasets")

    queries = select_queries(load_queries(query_file), args.query_ids, args.limit)
    output_dir = ensure_dir(args.output_dir / args.run_id)
    archive_incomplete_results(output_dir, queries)
    if not args.rerun_existing:
        done = completed_query_ids(output_dir)
        queries = [query for query in queries if query.query_id not in done]
    if not queries:
        print("[browsecomp] no queries to run", flush=True)
        return

    client = docker.from_env()
    build_root = ensure_dir(output_dir / "trace_metadata" / "docker_build")
    image_name = ensure_browsecomp_image(
        client,
        image_name=args.image,
        claude_version=args.claude_version,
        base_image=args.docker_base_image,
        build_root=build_root,
        force_rebuild=args.force_rebuild_image,
    )

    parsed_mcp_url = urlsplit(args.mcp_url or "")
    agent_network = args.agent_network
    if agent_network == "auto":
        agent_network = (
            "host"
            if args.mcp_url
            and parsed_mcp_url.hostname in {"localhost", "127.0.0.1", "::1"}
            else "internal"
        )

    network_name: str | None = None
    network: Network | None = None
    proxy: Container | None = None
    if agent_network == "internal":
        ensure_proxy_image(client, build_root)
        network_name = f"trace-browsecomp-{slug(args.run_id, 80)}"
        network = ensure_network(client, network_name)
        allowed_hosts = list(args.allowed_host)
        if args.allow_runtime_hf_downloads:
            allowed_hosts.extend(
                [
                    "huggingface.co",
                    "cdn-lfs.huggingface.co",
                    "cdn-lfs-us-1.huggingface.co",
                    "cas-bridge.xethub.hf.co",
                    "cas-server.xethub.hf.co",
                    "transfer.xethub.hf.co",
                ]
            )
        proxy = start_proxy(client, network, args.run_id, allowed_hosts)
    retriever: Container | None = None

    try:
        if args.mcp_url:
            mcp_url = args.mcp_url
            print(f"[browsecomp] using external MCP server: {mcp_url}", flush=True)
        else:
            assert network is not None
            assert container_index_pattern is not None
            retriever, mcp_url = start_retriever(
                client=client,
                network=network,
                image_name=image_name,
                run_id=args.run_id,
                browsecomp_path=browsecomp_path,
                hf_home=hf_home,
                index_container_pattern=container_index_pattern,
                extra_volumes=index_volumes,
                retriever_model=args.retriever_model,
                k=args.k,
                snippet_max_tokens=args.snippet_max_tokens,
                include_get_document=args.include_get_document,
                offline_hf=not args.allow_runtime_hf_downloads,
                gpus=args.gpus,
            )
            print("[browsecomp] waiting for retriever MCP server", flush=True)
            wait_for_retriever(retriever, args.retriever_startup_timeout)
            print(f"[browsecomp] retriever ready: {mcp_url}", flush=True)

        manifest = {
            "run_id": args.run_id,
            "model_name": f"claude-code-{args.claude_version}__{args.model}__qwen3-embedding-8b",
            "model": args.model,
            "claude_version": args.claude_version,
            "image_name": image_name,
            "browsecomp_path": str(browsecomp_path),
            "query_file": str(query_file),
            "index_host_pattern": host_index_pattern,
            "index_container_pattern": container_index_pattern,
            "index_shards": len(index_matches),
            "retriever_model": args.retriever_model,
            "agent_network": agent_network,
            "subagent_mode": args.subagent_mode,
            "k": args.k,
            "snippet_max_tokens": args.snippet_max_tokens,
            "include_get_document": args.include_get_document,
            "mcp_url": mcp_url,
            "queries": len(queries),
            "started_at": time.time(),
        }
        trace_metadata_dir = ensure_dir(output_dir / "trace_metadata")
        write_json(trace_metadata_dir / "manifest.json", manifest)

        results = collect_results(
            client=client,
            queries=queries,
            image_name=image_name,
            network_name=network_name,
            output_dir=output_dir,
            run_id=args.run_id,
            model=args.model,
            claude_version=args.claude_version,
            effort=args.effort,
            max_agent_seconds=args.max_agent_seconds,
            max_turns=args.max_turns,
            max_budget_usd=args.max_budget_usd,
            include_get_document=args.include_get_document,
            subagent_mode=args.subagent_mode,
            mcp_url=mcp_url,
            max_workers=args.max_workers,
            agent_network=agent_network,
            use_proxy=agent_network == "internal",
        )
        manifest["ended_at"] = time.time()
        manifest["completed"] = sum(1 for result in results if result.completed)
        manifest["results"] = [asdict(result) for result in results]
        write_json(trace_metadata_dir / "manifest.json", manifest)
        write_json(trace_metadata_dir / "summary.json", [asdict(result) for result in results])
        print(f"[browsecomp] run output: {output_dir}", flush=True)
    finally:
        trace_metadata_dir = ensure_dir(output_dir / "trace_metadata")
        if retriever is not None:
            try:
                logs = retriever.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
                (trace_metadata_dir / "retriever.log").write_text(logs)
            except Exception:
                pass
        if proxy is not None:
            try:
                proxy_logs = proxy.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
                (trace_metadata_dir / "proxy.log").write_text(proxy_logs)
            except Exception:
                pass
        if not args.keep_containers:
            if retriever is not None:
                try:
                    retriever.remove(force=True)
                except Exception:
                    pass
            if proxy is not None:
                try:
                    proxy.remove(force=True)
                except Exception:
                    pass
            if network is not None:
                try:
                    network.remove()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
