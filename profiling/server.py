# SPDX-License-Identifier: Apache-2.0
"""Start, watch and stop one vLLM server for a (model, layout); record its cache capacity."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from profiling.config import PORT, URL, Environment, ModelSpec, serve_command


def http_get(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (localhost only)
        return response.read().decode()


def gpu_memory_used_mib() -> list[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return [int(x) for x in out.split()]
    except Exception:
        return []


def parse_cache_config(metrics_text: str) -> dict:
    """``vllm:cache_config_info{block_size="...",kv_cache_size_tokens="...",...} 1`` -> label dict."""
    m = re.search(r'vllm:cache_config_info\{([^}]*)\}', metrics_text)
    if not m:
        return {}
    return dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))


def parse_engine_log(text: str) -> dict:
    def last(pattern, cast=str):
        found = re.findall(pattern, text)
        return cast(found[-1]) if found else None
    kv = last(r"GPU KV cache size: ([\d,]+) tokens")
    return dict(
        kv_cache_tokens=int(kv.replace(",", "")) if kv else None,
        max_concurrency=last(r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x", float),
        attention_block_size=last(r"[Ss]etting attention block size to (\d+) tokens", int),
        available_kv_memory_gib=[float(x) for x in re.findall(r"Available KV cache memory: ([\d.]+) GiB", text)],
        model_loading_s=last(r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds", float),
        graph_capture_s=last(r"Graph capturing finished in (\d+) secs", int),
        non_default_args=last(r"non-default args: (\{.*\})"),
    )


class VllmServer:
    def __init__(self, env: Environment, spec: ModelSpec, layout: str, log_path: Path, eager: bool = False,
                 port: int = PORT):
        self.env, self.spec, self.layout, self.log_path, self.eager, self.port = env, spec, layout, log_path, eager, port
        self.url = f"http://127.0.0.1:{port}"
        self.command = serve_command(env, spec, layout, eager=eager, port=port)
        self.process: subprocess.Popen | None = None
        self.startup_s: float | None = None

    def start(self, timeout_s: float = 45 * 60) -> dict:
        if gpu_memory_used_mib() and max(gpu_memory_used_mib()) > 2000:
            raise RuntimeError(f"GPUs are not free: {gpu_memory_used_mib()} MiB in use")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        log.write((" ".join(self.command) + "\n").encode())
        t0 = time.time()
        # new session: the engine core and the TP workers inherit the process group, so stop() reaches them all
        self.process = subprocess.Popen(self.command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                        env=os.environ.copy())
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"server exited with {self.process.returncode} during startup (see {self.log_path})")
            try:
                http_get(f"{self.url}/v1/models")
                break
            except Exception:
                pass
            if time.time() - t0 > timeout_s:
                self.stop()
                raise TimeoutError(f"server not ready after {timeout_s} s (see {self.log_path})")
            time.sleep(5)
        self.startup_s = round(time.time() - t0, 1)
        return self.describe()

    def describe(self) -> dict:
        metrics = ""
        try:
            metrics = http_get(f"{self.url}/metrics", timeout=15)
        except Exception:
            pass
        info = dict(model=self.spec.model_id, layout=self.layout, command=self.command, startup_s=self.startup_s,
                    host=self.env.host, dtype=self.env.dtype, eager=self.eager, log=str(self.log_path),
                    cache_config=parse_cache_config(metrics), gpu_memory_used_mib=gpu_memory_used_mib())
        if self.log_path.exists():
            info["engine"] = parse_engine_log(self.log_path.read_text(errors="replace"))
        return info

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self, grace_s: float = 30) -> None:
        if self.process is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        t0 = time.time()
        while self.process.poll() is None and time.time() - t0 < grace_s:
            time.sleep(1)
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=30)
        self.process = None
        # engine workers occasionally outlive the group: give the driver a moment, then check the GPUs
        for _ in range(12):
            used = gpu_memory_used_mib()
            if not used or max(used) < 1000:
                return
            time.sleep(5)
        subprocess.run(["pkill", "-9", "-f", "VLLM::"], check=False)
        time.sleep(5)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str) + "\n")
