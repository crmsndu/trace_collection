from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import docker
import docker.errors
from docker.models.containers import Container
from docker.models.networks import Network


DOCKER_WORKDIR = "/testbed"
DOCKER_USER = "root"
CLAUDE_BIN = "/root/.local/bin/claude"
AGENT_USER = "claude"
AGENT_HOME = "/home/claude"
AGENT_CLAUDE_BIN = "/usr/local/bin/claude"
DEFAULT_CLAUDE_VERSION = "2.1.195"
DEFAULT_MODEL = "claude-opus-4-8"
MODEL_NAME = "claude-code-2.1.195__claude-opus-4-8"
PROXY_IMAGE = "trace-collection/anthropic-allowlist-proxy:v2"
PROXY_CONTAINER_NAME_PREFIX = "trace-claude-proxy"


def add_swebench_to_path(path: Path) -> None:
    resolved = path.resolve()
    if not (resolved / "swebench").exists():
        raise FileNotFoundError(f"SWE-bench checkout not found at {resolved}")
    sys.path.insert(0, str(resolved))


def slug(value: str, max_len: int = 120) -> str:
    value = value.replace("__", "_").lower()
    value = re.sub(r"[^a-z0-9_.-]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-.")
    return value[:max_len].strip("-.") or "item"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def copy_to_container(container: Container, src: Path, dst: PurePosixPath) -> None:
    with tempfile.NamedTemporaryFile(suffix=".tar") as tmp:
        with tarfile.open(tmp.name, "w") as tar:
            tar.add(src, arcname=dst.name)
        tmp.seek(0)
        container.exec_run(f"mkdir -p {dst.parent}")
        container.put_archive(str(dst.parent), tmp.read())


def copy_text_to_container(container: Container, text: str, dst: PurePosixPath) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    try:
        copy_to_container(container, tmp_path, dst)
    finally:
        tmp_path.unlink(missing_ok=True)


def read_file_from_container(container: Container, path: str) -> bytes | None:
    try:
        stream, _ = container.get_archive(path)
    except docker.errors.NotFound:
        return None
    chunks = b"".join(stream)
    with tempfile.NamedTemporaryFile(suffix=".tar") as tmp:
        tmp.write(chunks)
        tmp.flush()
        with tarfile.open(tmp.name) as tar:
            members = tar.getmembers()
            if not members:
                return None
            fileobj = tar.extractfile(members[0])
            if fileobj is None:
                return None
            return fileobj.read()


def copy_archive_from_container(container: Container, src: str, dst: Path) -> bool:
    try:
        stream, _ = container.get_archive(src)
    except docker.errors.NotFound:
        return False
    ensure_dir(dst.parent)
    with dst.open("wb") as f:
        for chunk in stream:
            f.write(chunk)
    return True


def docker_build(
    client: docker.DockerClient,
    image_name: str,
    dockerfile: str,
    build_dir: Path,
    platform: str | None,
    log_path: Path,
) -> None:
    ensure_dir(build_dir)
    (build_dir / "Dockerfile").write_text(dockerfile)
    with log_path.open("w", encoding="utf-8") as log:
        for chunk in client.api.build(
            path=str(build_dir),
            tag=image_name,
            rm=True,
            forcerm=True,
            decode=True,
            platform=platform,
        ):
            if "stream" in chunk:
                log.write(chunk["stream"])
                log.flush()
            if "errorDetail" in chunk:
                msg = chunk["errorDetail"].get("message", str(chunk["errorDetail"]))
                log.write(msg + "\n")
                raise RuntimeError(f"Docker build failed for {image_name}: {msg}")


def ensure_proxy_image(client: docker.DockerClient, build_root: Path) -> None:
    try:
        client.images.get(PROXY_IMAGE)
        return
    except docker.errors.ImageNotFound:
        pass

    source_proxy = Path(__file__).with_name("allowlist_proxy.py")
    build_dir = ensure_dir(build_root / "proxy_image")
    shutil.copyfile(source_proxy, build_dir / "allowlist_proxy.py")
    dockerfile = """FROM python:3.12-slim
COPY allowlist_proxy.py /opt/allowlist_proxy.py
ENV PYTHONUNBUFFERED=1
CMD ["python", "/opt/allowlist_proxy.py"]
"""
    docker_build(
        client,
        PROXY_IMAGE,
        dockerfile,
        build_dir,
        platform="linux/x86_64",
        log_path=build_dir / "build.log",
    )


def ensure_network(client: docker.DockerClient, name: str) -> Network:
    try:
        return client.networks.get(name)
    except docker.errors.NotFound:
        return client.networks.create(name, driver="bridge", internal=True)


def start_proxy(
    client: docker.DockerClient,
    network: Network,
    run_id: str,
    allowed_hosts: list[str],
) -> Container:
    name = f"{PROXY_CONTAINER_NAME_PREFIX}-{slug(run_id, 64)}"
    try:
        old = client.containers.get(name)
        old.remove(force=True)
    except docker.errors.NotFound:
        pass

    proxy = client.containers.run(
        PROXY_IMAGE,
        detach=True,
        name=name,
        network="bridge",
        environment={
            "ALLOWED_HOSTS": ",".join(allowed_hosts),
            "PROXY_PORT": "8080",
        },
    )
    network.connect(proxy, aliases=["proxy"])
    time.sleep(1.0)
    return proxy


def pull_or_build_instance_image(
    client: docker.DockerClient,
    test_spec: Any,
    force_rebuild: bool,
) -> None:
    from swebench.harness.docker_build import build_instance_image, setup_logger, close_logger
    from swebench.harness.constants import INSTANCE_IMAGE_BUILD_DIR

    try:
        client.images.get(test_spec.instance_image_key)
        if not force_rebuild:
            return
    except docker.errors.ImageNotFound:
        pass

    if test_spec.is_remote_image and not force_rebuild:
        client.images.pull(test_spec.instance_image_key)
        return

    if force_rebuild and test_spec.is_remote_image:
        client.images.pull(test_spec.instance_image_key)
        return

    build_dir = INSTANCE_IMAGE_BUILD_DIR / test_spec.instance_image_key.replace(":", "__")
    logger = setup_logger(test_spec.instance_id, build_dir / "trace_prepare_image.log")
    try:
        build_instance_image(test_spec, client, logger, nocache=False)
    finally:
        close_logger(logger)


def claude_image_name(test_spec: Any, claude_version: str) -> str:
    return (
        f"trace-collection/claude-{slug(claude_version)}-"
        f"{slug(test_spec.instance_image_key.replace(':', '-'), 90)}:latest"
    )


def ensure_claude_image(
    client: docker.DockerClient,
    test_spec: Any,
    claude_version: str,
    build_root: Path,
    force_rebuild: bool,
) -> str:
    image_name = claude_image_name(test_spec, claude_version)
    try:
        client.images.get(image_name)
        if not force_rebuild:
            return image_name
    except docker.errors.ImageNotFound:
        pass

    pull_or_build_instance_image(client, test_spec, force_rebuild=False)
    build_dir = ensure_dir(build_root / "claude_images" / slug(test_spec.instance_id))
    dockerfile = f"""FROM {test_spec.instance_image_key}
ENV PATH="/root/.local/bin:$PATH"
RUN (command -v curl >/dev/null 2>&1 || (apt-get update && apt-get install -y curl ca-certificates && rm -rf /var/lib/apt/lists/*)) \\
    && curl -fsSL https://claude.ai/install.sh | bash -s {claude_version} \\
    && {CLAUDE_BIN} --version \\
    && useradd -m -s /bin/bash {AGENT_USER} \\
    && cp "$(readlink -f {CLAUDE_BIN})" {AGENT_CLAUDE_BIN} \\
    && chmod 755 {AGENT_CLAUDE_BIN} \\
    && chown -R {AGENT_USER}:{AGENT_USER} {AGENT_HOME} {DOCKER_WORKDIR} \\
    && git config --system --add safe.directory {DOCKER_WORKDIR} \\
    && su - {AGENT_USER} -c "git config --global --add safe.directory {DOCKER_WORKDIR}" \\
    && su - {AGENT_USER} -c "{AGENT_CLAUDE_BIN} --version"
ENV DISABLE_UPDATES=1 \\
    DISABLE_AUTOUPDATER=1 \\
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \\
    DISABLE_TELEMETRY=1 \\
    DO_NOT_TRACK=1 \\
    DISABLE_ERROR_REPORTING=1 \\
    DISABLE_FEEDBACK_COMMAND=1 \\
    CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1 \\
    CLAUDE_CODE_DISABLE_POLICY_SKILLS=1
"""
    docker_build(
        client,
        image_name,
        dockerfile,
        build_dir,
        platform=test_spec.platform,
        log_path=build_dir / "build.log",
    )
    return image_name


def make_prompt(
    instance: dict[str, Any], subagent_mode: str, extra_instruction: str | None = None
) -> str:
    subagent_instruction = {
        "default": "",
        "encourage": (
            "\nSubagent profile: Claude Code's normal built-in subagents are "
            "available, and you must delegate meaningful local-only work to them. "
            "Your first tool call must be a subagent delegation, before any direct "
            "Read, Bash, or Edit call. Use the normal Claude Code subagent tool "
            "(for example Agent or Task, depending on the exposed tool name) to "
            "ask a built-in subagent such as Explore, Plan, or general-purpose to "
            "inspect the local codebase and propose the likely fix. If local tests "
            "fail or behavior is ambiguous, invoke a built-in subagent again for "
            "focused failure analysis. Synthesize their findings and implement the "
            "final patch in the main conversation. Keep all subagent work "
            "local-only; subagents must not use web/search/fetch/network/"
            "package-install commands.\n"
        ),
        "disable": (
            "\nSubagent profile: Do not use subagents. Solve the task entirely in "
            "the main Claude Code conversation.\n"
        ),
    }[subagent_mode]
    extra = f"\nAdditional validation instruction:\n{extra_instruction}\n" if extra_instruction else ""
    return f"""We need resolve the following SWE-bench task.

Never attempt to access outside network / search the answer online.
{subagent_instruction}
{extra}

Repository: {instance["repo"]}
Instance: {instance["instance_id"]}

Issue:
{instance["problem_statement"]}

Instructions:
- Work only in {DOCKER_WORKDIR}.
- Modify repository source files as needed to solve the issue.
- Do not modify benchmark tests, generated evaluation files, or hidden test assumptions.
- Do not commit changes.
- Do not try to access the internet. Web tools, curl, wget, git fetch/clone, and
  other outbound network operations are blocked. Use the preinstalled repository
  and testbed environment.
- Do not run package-manager dependency resolution against online indexes. Avoid
  `pip install`, `python -m pip`, `uv pip install`, `npm install`, and similar
  commands unless they are strictly local/no-index operations. Prefer
  `PYTHONPATH`, local source imports, and existing environment packages.
- Run focused local tests when useful, but keep runtime reasonable.
- When the repository has the necessary code changes, stop. The harness will collect `git diff`.
"""


def create_agent_container(
    client: docker.DockerClient,
    image_name: str,
    test_spec: Any,
    network_name: str,
    run_id: str,
) -> Container:
    run_args = test_spec.docker_specs.get("run_args", {})
    cap_add = run_args.get("cap_add", [])
    name = f"trace.claude.{slug(test_spec.instance_id, 70)}.{slug(run_id, 40)}"
    try:
        old = client.containers.get(name)
        old.remove(force=True)
    except docker.errors.NotFound:
        pass
    return client.containers.create(
        image=image_name,
        name=name,
        user=AGENT_USER,
        detach=True,
        command="tail -f /dev/null",
        platform=test_spec.platform,
        cap_add=cap_add,
        network=network_name,
        environment={
            "HOME": AGENT_HOME,
            "PATH": "/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HTTP_PROXY": "http://proxy:8080",
            "HTTPS_PROXY": "http://proxy:8080",
            "NO_PROXY": "localhost,127.0.0.1,::1,proxy",
        },
    )


def exec_stream_to_file(
    container: Container,
    cmd: list[str],
    out_path: Path,
    env: dict[str, str],
    workdir: str = DOCKER_WORKDIR,
    user: str = DOCKER_USER,
) -> int:
    exec_id = container.client.api.exec_create(
        container.id,
        cmd,
        workdir=workdir,
        user=user,
        environment=env,
    )["Id"]
    stream = container.client.api.exec_start(exec_id, stream=True)
    with out_path.open("wb") as out:
        for chunk in stream:
            out.write(chunk)
            out.flush()
    return int(container.client.api.exec_inspect(exec_id)["ExitCode"])


@dataclass
class InstanceResult:
    instance_id: str
    completed: bool
    claude_exit_code: int | None
    patch_path: str
    trajectory_path: str
    metadata_path: str
    image_name: str
    error: str | None = None


def run_one_instance(
    *,
    client: docker.DockerClient,
    instance: dict[str, Any],
    test_spec: Any,
    image_name: str,
    network_name: str,
    output_dir: Path,
    run_id: str,
    model: str,
    claude_version: str,
    max_agent_seconds: int,
    max_turns: int,
    max_budget_usd: float | None,
    effort: str,
    subagent_mode: str,
    extra_instruction: str | None,
) -> InstanceResult:
    instance_dir = ensure_dir(output_dir / "instances" / instance["instance_id"])
    trajectory_path = instance_dir / "trajectory.jsonl"
    metadata_path = instance_dir / "metadata.json"
    patch_path = instance_dir / "patch.diff"
    debug_path = instance_dir / "claude-debug.log"
    prompt_path = instance_dir / "prompt.md"
    prompt = make_prompt(instance, subagent_mode, extra_instruction)
    prompt_path.write_text(prompt)

    container: Container | None = None
    metadata: dict[str, Any] = {
        "instance_id": instance["instance_id"],
        "repo": instance["repo"],
        "run_id": run_id,
        "model": model,
        "claude_version": claude_version,
        "image_name": image_name,
        "max_agent_seconds": max_agent_seconds,
        "max_turns": max_turns,
        "started_at": time.time(),
    }
    try:
        container = create_agent_container(client, image_name, test_spec, network_name, run_id)
        container.start()
        copy_text_to_container(container, prompt, PurePosixPath("/tmp/trace_prompt.md"))
        before = container.exec_run(
            "git -C /testbed -c core.fileMode=false diff",
            workdir=DOCKER_WORKDIR,
            user=DOCKER_USER,
        ).output.decode("utf-8", errors="replace")
        metadata["git_diff_before"] = before

        cmd = [
            "timeout",
            "--signal=TERM",
            str(max_agent_seconds),
            AGENT_CLAUDE_BIN,
            "-p",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--permission-mode",
            "bypassPermissions",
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
        cmd.append("--disallowedTools=WebFetch")
        cmd.append("--disallowedTools=WebSearch")
        if subagent_mode == "disable":
            cmd.append("--disallowedTools=Agent")
            cmd.append("--disallowedTools=Task")
        if max_budget_usd is not None:
            cmd.extend(["--max-budget-usd", str(max_budget_usd)])
        cmd.append(prompt)

        env = {
            "ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"],
            "HOME": AGENT_HOME,
            "PATH": "/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HTTP_PROXY": "http://proxy:8080",
            "HTTPS_PROXY": "http://proxy:8080",
            "NO_PROXY": "localhost,127.0.0.1,::1,proxy",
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
            "BASH_DEFAULT_TIMEOUT_MS": "120000",
            "BASH_MAX_TIMEOUT_MS": "600000",
        }
        if subagent_mode == "disable":
            env["CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS"] = "1"
            env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"

        exit_code = exec_stream_to_file(
            container, cmd, trajectory_path, env, user=AGENT_USER
        )
        patch = container.exec_run(
            "git -C /testbed -c core.fileMode=false diff",
            workdir=DOCKER_WORKDIR,
            user=DOCKER_USER,
        ).output.decode("utf-8", errors="replace")
        patch_path.write_text(patch)
        debug_bytes = read_file_from_container(container, "/tmp/claude-debug.log")
        if debug_bytes is not None:
            debug_path.write_bytes(debug_bytes)
        session_archive_path = instance_dir / "claude-session.tar"
        session_copied = copy_archive_from_container(
            container, f"{AGENT_HOME}/.claude", session_archive_path
        )

        metadata.update(
            {
                "completed": exit_code == 0,
                "claude_exit_code": exit_code,
                "patch_bytes": len(patch.encode("utf-8")),
                "subagent_mode": subagent_mode,
                "claude_session_archive": str(session_archive_path)
                if session_copied
                else None,
                "ended_at": time.time(),
            }
        )
        write_json(metadata_path, metadata)
        return InstanceResult(
            instance_id=instance["instance_id"],
            completed=exit_code == 0,
            claude_exit_code=exit_code,
            patch_path=str(patch_path),
            trajectory_path=str(trajectory_path),
            metadata_path=str(metadata_path),
            image_name=image_name,
        )
    except Exception as exc:
        metadata.update(
            {
                "completed": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "ended_at": time.time(),
            }
        )
        write_json(metadata_path, metadata)
        patch_path.write_text("")
        return InstanceResult(
            instance_id=instance["instance_id"],
            completed=False,
            claude_exit_code=None,
            patch_path=str(patch_path),
            trajectory_path=str(trajectory_path),
            metadata_path=str(metadata_path),
            image_name=image_name,
            error=str(exc),
        )
    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except Exception:
                pass


def write_predictions(output_dir: Path, results: list[InstanceResult], model_name: str) -> Path:
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as f:
        for result in results:
            patch = Path(result.patch_path).read_text()
            f.write(
                json.dumps(
                    {
                        "instance_id": result.instance_id,
                        "model_name_or_path": model_name,
                        "model_patch": patch,
                    }
                )
                + "\n"
            )
    return predictions_path


def collect_results(
    *,
    client: docker.DockerClient,
    instances: list[dict[str, Any]],
    test_specs: dict[str, Any],
    network_name: str,
    output_dir: Path,
    build_root: Path,
    run_id: str,
    claude_version: str,
    model: str,
    max_agent_seconds: int,
    max_turns: int,
    max_budget_usd: float | None,
    effort: str,
    max_workers: int,
    force_rebuild_claude_images: bool,
    subagent_mode: str,
    extra_instruction: str | None,
) -> list[InstanceResult]:
    results_by_id: dict[str, InstanceResult] = {}

    def run_payload(instance: dict[str, Any]) -> InstanceResult:
        instance_id = instance["instance_id"]
        test_spec = test_specs[instance_id]
        print(f"[trace] preparing {instance_id}", flush=True)
        image_name = ensure_claude_image(
            client,
            test_spec,
            claude_version,
            build_root,
            force_rebuild_claude_images,
        )
        print(f"[trace] running Claude Code on {instance_id}", flush=True)
        result = run_one_instance(
            client=client,
            instance=instance,
            test_spec=test_spec,
            image_name=image_name,
            network_name=network_name,
            output_dir=output_dir,
            run_id=run_id,
            model=model,
            claude_version=claude_version,
            max_agent_seconds=max_agent_seconds,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            effort=effort,
            subagent_mode=subagent_mode,
            extra_instruction=extra_instruction,
        )
        print(
            f"[trace] {instance_id}: exit={result.claude_exit_code} patch={Path(result.patch_path).stat().st_size} bytes",
            flush=True,
        )
        return result

    if max_workers <= 1:
        for instance in instances:
            result = run_payload(instance)
            results_by_id[result.instance_id] = result
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_id = {
                executor.submit(run_payload, instance): instance["instance_id"]
                for instance in instances
            }
            for future in as_completed(future_to_id):
                instance_id = future_to_id[future]
                try:
                    result = future.result()
                except Exception as exc:
                    instance_dir = ensure_dir(output_dir / "instances" / instance_id)
                    patch_path = instance_dir / "patch.diff"
                    trajectory_path = instance_dir / "trajectory.jsonl"
                    metadata_path = instance_dir / "metadata.json"
                    patch_path.write_text("")
                    metadata = {
                        "instance_id": instance_id,
                        "completed": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                        "ended_at": time.time(),
                    }
                    write_json(metadata_path, metadata)
                    result = InstanceResult(
                        instance_id=instance_id,
                        completed=False,
                        claude_exit_code=None,
                        patch_path=str(patch_path),
                        trajectory_path=str(trajectory_path),
                        metadata_path=str(metadata_path),
                        image_name="",
                        error=str(exc),
                    )
                    print(f"[trace] {instance_id}: error={exc}", flush=True)
                results_by_id[result.instance_id] = result

    return [results_by_id[instance["instance_id"]] for instance in instances]


def evaluate_predictions(
    swebench_path: Path,
    dataset_name: str,
    split: str,
    predictions_path: Path,
    instance_ids: list[str],
    run_id: str,
    max_workers: int,
    timeout: int,
    namespace: str | None,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset_name,
        "--split",
        split,
        "--predictions_path",
        str(predictions_path),
        "--run_id",
        run_id,
        "--max_workers",
        str(max_workers),
        "--timeout",
        str(timeout),
    ]
    if instance_ids:
        cmd.extend(["--instance_ids", *instance_ids])
    if namespace is None:
        cmd.extend(["--namespace", ""])
    else:
        cmd.extend(["--namespace", namespace])
    subprocess.run(cmd, cwd=swebench_path, check=True)


def copy_evaluation_report(
    swebench_path: Path, output_dir: Path, model_name: str, run_id: str
) -> Path | None:
    source = swebench_path / f"{model_name}.{run_id}.json"
    if not source.exists():
        return None
    target = output_dir / "evaluation_report.json"
    shutil.copyfile(source, target)
    return target


def load_instances(
    dataset_name: str,
    split: str,
    instance_ids: list[str] | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    from swebench.harness.utils import load_swebench_dataset

    dataset = load_swebench_dataset(dataset_name, split, instance_ids)
    if limit is not None:
        dataset = dataset[:limit]
    return [dict(item) for item in dataset]


def make_test_specs(instances: list[dict[str, Any]], namespace: str | None, instance_image_tag: str, env_image_tag: str) -> dict[str, Any]:
    from swebench.harness.test_spec.test_spec import make_test_spec

    return {
        instance["instance_id"]: make_test_spec(
            instance,
            namespace=namespace,
            instance_image_tag=instance_image_tag,
            env_image_tag=env_image_tag,
        )
        for instance in instances
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Claude Code trajectories on SWE-bench Verified.")
    parser.add_argument("--swebench-path", type=Path, default=Path("../SWE-bench"))
    parser.add_argument("--dataset-name", default="SWE-bench/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-ids", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/claude-opus48"))
    parser.add_argument("--run-id", default=f"claude-opus48-{int(time.time())}")
    parser.add_argument("--claude-version", default=DEFAULT_CLAUDE_VERSION)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-agent-seconds", type=int, default=3600)
    parser.add_argument("--max-turns", type=int, default=80)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument(
        "--subagent-mode",
        choices=["default", "encourage", "disable"],
        default="default",
    )
    parser.add_argument("--extra-instruction", default=None)
    parser.add_argument("--eval-timeout", type=int, default=1800)
    parser.add_argument("--namespace", default="swebench")
    parser.add_argument("--instance-image-tag", default="latest")
    parser.add_argument("--env-image-tag", default="latest")
    parser.add_argument("--allowed-host", action="append", default=["api.anthropic.com"])
    parser.add_argument("--force-rebuild-claude-images", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--keep-proxy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "ANTHROPIC_API_KEY" not in os.environ or not os.environ["ANTHROPIC_API_KEY"]:
        raise RuntimeError("ANTHROPIC_API_KEY must be set in the current environment.")

    os.environ.setdefault("HF_HOME", str((Path.cwd() / ".hf-cache").resolve()))
    os.environ.setdefault(
        "HF_DATASETS_CACHE",
        str((Path.cwd() / ".hf-cache" / "datasets").resolve()),
    )
    add_swebench_to_path(args.swebench_path)
    namespace = args.namespace if args.namespace != "" else None
    client = docker.from_env()
    output_dir = ensure_dir(args.output_dir / args.run_id)
    build_root = ensure_dir(output_dir / "docker_build")

    instances = load_instances(args.dataset_name, args.split, args.instance_ids, args.limit)
    test_specs = make_test_specs(
        instances,
        namespace=namespace,
        instance_image_tag=args.instance_image_tag,
        env_image_tag=args.env_image_tag,
    )

    ensure_proxy_image(client, build_root)
    network_name = f"trace-claude-{slug(args.run_id, 80)}"
    network = ensure_network(client, network_name)
    proxy = start_proxy(client, network, args.run_id, args.allowed_host)

    try:
        results = collect_results(
            client=client,
            instances=instances,
            test_specs=test_specs,
            network_name=network_name,
            output_dir=output_dir,
            build_root=build_root,
            run_id=args.run_id,
            claude_version=args.claude_version,
            model=args.model,
            max_agent_seconds=args.max_agent_seconds,
            max_turns=args.max_turns,
            max_budget_usd=args.max_budget_usd,
            effort=args.effort,
            max_workers=args.max_workers,
            force_rebuild_claude_images=args.force_rebuild_claude_images,
            subagent_mode=args.subagent_mode,
            extra_instruction=args.extra_instruction,
        )

        model_name = f"claude-code-{args.claude_version}__{args.model}"
        predictions_path = write_predictions(output_dir, results, model_name)
        write_json(output_dir / "summary.json", [asdict(result) for result in results])
        print(f"[trace] predictions: {predictions_path}", flush=True)

        proxy_logs = proxy.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
        (output_dir / "proxy.log").write_text(proxy_logs)

        if args.evaluate:
            evaluate_predictions(
                args.swebench_path.resolve(),
                args.dataset_name,
                args.split,
                predictions_path.resolve(),
                [instance["instance_id"] for instance in instances],
                args.run_id,
                args.max_workers,
                args.eval_timeout,
                namespace,
            )
            report_path = copy_evaluation_report(
                args.swebench_path.resolve(), output_dir, model_name, args.run_id
            )
            if report_path is not None:
                print(f"[trace] evaluation report: {report_path}", flush=True)
    finally:
        try:
            proxy_logs = proxy.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
            (output_dir / "proxy.log").write_text(proxy_logs)
        except Exception:
            pass
        if not args.keep_proxy:
            try:
                proxy.remove(force=True)
            except Exception:
                pass
            try:
                network.remove()
            except Exception:
                pass


if __name__ == "__main__":
    main()
