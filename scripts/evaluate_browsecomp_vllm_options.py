from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("browsecomp_evaluate_run", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load evaluator from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run BrowseComp-Plus evaluate_run.py while injecting extra vLLM LLM() "
            "constructor options."
        )
    )
    parser.add_argument(
        "--evaluate-run-script",
        type=Path,
        default=Path("../BrowseComp-Plus/scripts_evaluation/evaluate_run.py"),
    )
    parser.add_argument("--vllm-disable-custom-all-reduce", action="store_true")
    parser.add_argument("--vllm-enforce-eager", action="store_true")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--vllm-max-seq-len-to-capture", type=int, default=None)
    wrapper_args, evaluator_args = parser.parse_known_args()

    evaluator_path = wrapper_args.evaluate_run_script.resolve()
    evaluator = load_module(evaluator_path)
    original_llm = evaluator.LLM

    def patched_llm(*args, **kwargs):
        if wrapper_args.vllm_disable_custom_all_reduce:
            kwargs["disable_custom_all_reduce"] = True
        if wrapper_args.vllm_enforce_eager:
            kwargs["enforce_eager"] = True
        if wrapper_args.vllm_gpu_memory_utilization is not None:
            kwargs["gpu_memory_utilization"] = wrapper_args.vllm_gpu_memory_utilization
        if wrapper_args.vllm_max_seq_len_to_capture is not None:
            kwargs["max_seq_len_to_capture"] = wrapper_args.vllm_max_seq_len_to_capture
        return original_llm(*args, **kwargs)

    evaluator.LLM = patched_llm
    sys.argv = [str(evaluator_path), *evaluator_args]
    evaluator.main()


if __name__ == "__main__":
    main()
