# SPDX-License-Identifier: Apache-2.0
"""Shared configuration: models, layouts, AIPerf flags (Hazem's), paths and environment.

Hazem's client (handover/hazem/launch/jamba-sg-tp.experiment.sh, wip-2026-12-21/home/jamba-tp.experiment.sh):
  aiperf profile --model <id> --url http://127.0.0.1:8000 --endpoint-type completions --streaming
      --public-dataset spec_bench --concurrency <list> --osl 128 --extra-inputs temperature:0 min_tokens:1
      --request-count 960 --ui simple --output-artifact-dir <dir>
Hazem's server (wip-2026-12-21/jamba-sg-fair/serve.sh):
  vllm serve <model> --dtype float16 --tensor-parallel-size 4 --enable-expert-parallel --enforce-eager [SG flags]
Differences here, all decided with the user: ignore_eos:true (exactly 128 output tokens), CUDA graphs on, EP on for
every MoE model, max_num_seqs 256 so that 256 in flight is admitted, 8 warm-up requests before the first level.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results" / "sweeps"
LOGS_ROOT = REPO_ROOT / "logs"

LEVELS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
REQUESTS_PER_LEVEL = 960          # two passes over the 480 SpecBench prompts, as Hazem
WARMUP_REQUESTS = 8
OUTPUT_TOKENS = 128
DATASET = "spec_bench"
PORT = 8000
URL = f"http://127.0.0.1:{PORT}"
TP_SIZE = 4


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    short: str
    max_model_len: int
    gpu_memory_utilization: float
    expert_parallel: bool
    notes: str = ""


MODELS: dict[str, ModelSpec] = {
    m.model_id: m
    for m in (
        ModelSpec("state-spaces/mamba-2.8b-hf", "mamba-2.8b", 4096, 0.90, False, "Mamba-1, no MoE"),
        ModelSpec("ai21labs/Jamba-v0.1", "jamba-v0.1", 2048, 0.95, True,
                  "52B total / 12B active; 24 GiB of fp16 weights per 32 GB card, hence 2048 and 0.95"),
        # MoE hybrids: not measurable on V100 (Triton fused-MoE kernel runs on CUDA cores there, sweep plan
        # section 10); kept for the Ampere/Hopper run.
        ModelSpec("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron-3-nano", 4096, 0.90, True, "Mamba-2 hybrid MoE"),
        ModelSpec("Qwen/Qwen3.5-35B-A3B", "qwen3.5-35b-a3b", 4096, 0.90, True, "GDN hybrid MoE"),
        # Dense hybrids of the same mixer families, the V100 substitutes (user decision 2026-12-27, option b).
        ModelSpec("nvidia/Nemotron-H-8B-Base-8K", "nemotron-h-8b", 4096, 0.90, False,
                  "dense Mamba-2 hybrid: 24 Mamba-2 + 24 MLP + 4 attention layers, 15 GiB bf16 weights"),
        ModelSpec("Qwen/Qwen3.5-9B", "qwen3.5-9b", 4096, 0.90, False,
                  "dense GDN hybrid: 24 GDN + 8 attention layers, 18 GiB; VL checkpoint served on text prompts"),
    )
}

# Models of the V100 campaign (`spec_bench_v100_car`): Mamba-1, dense Mamba-2 hybrid, dense GDN hybrid.
V100_CAMPAIGN = ["state-spaces/mamba-2.8b-hf", "nvidia/Nemotron-H-8B-Base-8K", "Qwen/Qwen3.5-9B"]

SG_BASE = ["--enable-sg-parallel", "--tensor-parallel-ssm-size", "2", "--tensor-parallel-gate-size", "2"]
LAYOUTS: dict[str, list[str]] = {
    "tp4": [],
    "split2p2": SG_BASE,                        # Hazem's fixed-role split
    "split2p2rot": SG_BASE + ["--sg-rotate-roles"],
    # Control arm, not in the default set: stock TP with vLLM's custom all-reduce kernel disabled, so that every
    # collective goes through NCCL as the split's do (the split's PRODUCT join and role-group SUM cannot use the
    # custom all-reduce, which only implements SUM over the whole TP group). Separates "collective backend" from
    # "placement" in the TP-vs-split gap on NVLink hardware.
    "tp4-nccl": ["--disable-custom-all-reduce"],
}
DEFAULT_LAYOUTS = ["tp4", "split2p2rot", "split2p2"]


def model_spec(model_id: str) -> ModelSpec:
    if model_id in MODELS:
        return MODELS[model_id]
    matches = [m for m in MODELS.values() if m.short == model_id or model_id.lower() in m.model_id.lower()]
    if len(matches) != 1:
        raise SystemExit(f"unknown model {model_id!r}; known: {sorted(MODELS)}")
    return matches[0]


@dataclass
class Environment:
    """Interpreters and runtime settings; the same ones scripts/sg/env.sh exports in local mode."""

    python: Path = field(default_factory=lambda: Path(os.environ.get("MMP_PY", str(Path.home() / "mmp-venv/bin/python"))))
    aiperf: Path = field(default_factory=lambda: Path(os.environ.get("MMP_AIPERF", str(REPO_ROOT / ".aiperf-venv/bin/aiperf"))))
    dtype: str = field(default_factory=lambda: os.environ.get("MMP_DTYPE", "float16"))
    host: str = field(default_factory=lambda: socket.gethostname())

    @property
    def vllm(self) -> Path:
        return self.python.parent / "vllm"

    def check(self) -> None:
        for name, path in (("python", self.python), ("vllm", self.vllm), ("aiperf", self.aiperf)):
            if not path.exists():
                raise SystemExit(f"{name} not found at {path}; source scripts/sg/env.sh or set MMP_PY / MMP_AIPERF")


MAX_NUM_SEQS = 256


def engine_args(env: Environment, spec: ModelSpec, layout: str, eager: bool = False) -> list[str]:
    """Engine flags shared by the sweep servers (`vllm serve`), the traces and the ncu runs (`vllm bench latency`):
    precision, TP 4, the layout's SG flags, the model's context and memory settings, EP for MoE models."""
    args = [
        "--dtype", env.dtype,
        "--tensor-parallel-size", str(TP_SIZE),
        *LAYOUTS[layout],
        "--max-model-len", str(spec.max_model_len),
        "--max-num-seqs", str(MAX_NUM_SEQS),
        "--gpu-memory-utilization", str(spec.gpu_memory_utilization),
    ]
    if spec.expert_parallel:
        args.append("--enable-expert-parallel")
    if eager:
        args.append("--enforce-eager")
    return args


def serve_command(env: Environment, spec: ModelSpec, layout: str, eager: bool = False, port: int = PORT) -> list[str]:
    return [str(env.vllm), "serve", spec.model_id, *engine_args(env, spec, layout, eager),
            "--port", str(port), "--host", "127.0.0.1"]


def aiperf_command(env: Environment, spec: ModelSpec, levels: list[int], artifact_dir: Path, *,
                   requests: int = REQUESTS_PER_LEVEL, warmup: int = WARMUP_REQUESTS, ignore_eos: bool = True,
                   url: str = URL) -> list[str]:
    extra = ["temperature:0", "min_tokens:1"] + (["ignore_eos:true"] if ignore_eos else [])
    return [
        str(env.aiperf), "profile",
        "--model", spec.model_id, "--url", url,
        "--endpoint-type", "completions", "--streaming",
        "--public-dataset", DATASET,
        "--concurrency", ",".join(str(c) for c in levels),
        "--osl", str(OUTPUT_TOKENS),
        "--extra-inputs", *extra,
        "--request-count", str(requests),
        "--warmup-request-count", str(warmup),
        "--output-artifact-dir", str(artifact_dir),
        "--ui", "simple",
    ]
