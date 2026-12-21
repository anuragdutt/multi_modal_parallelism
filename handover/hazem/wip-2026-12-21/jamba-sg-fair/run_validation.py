"""Launch each model separately on loopback and run identical HTTP clients."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

base = Path(__file__).resolve().parent
model = "ai21labs/Jamba-v0.1"
sg = [
    "--enable-sg-parallel",
    "--sg-rotate-roles",
    "--tensor-parallel-gate-size",
    "2",
    "--tensor-parallel-ssm-size",
    "2",
]
common = [
    "/vllm/.venv/bin/vllm",
    "serve",
    model,
    "--served-model-name",
    model,
    "--host",
    "127.0.0.1",
    "--port",
    "18051",
    "--dtype",
    "float16",
    "--tensor-parallel-size",
    "4",
    "--enable-expert-parallel",
    "--enforce-eager",
    "--logprobs-mode",
    "raw_logits",
    "--max-logprobs",
    "-1",
]
env = dict(
    os.environ,
    HF_HOME="/tmp/huggingface-cache",
    HF_HUB_OFFLINE="1",
    NCCL_P2P_DISABLE="1",
)
parser = argparse.ArgumentParser()
parser.add_argument("layouts", nargs="+", choices=["tp", "rotated", "legacy"])
args = parser.parse_args()
for layout in args.layouts:
    cwd = base / "original" if layout == "legacy" else Path("/vllm")
    actual_env = env.copy()
    if layout == "legacy":
        actual_env["PYTHONPATH"] = str(cwd)
    with (base / (layout + ".log")).open("w") as log:
        print(time.ctime(), "Starting", layout, flush=True)
        server = subprocess.Popen(
            common + ([] if layout == "tp" else sg),
            env=actual_env,
            cwd=cwd,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError(f"{layout} server exited, see log")
                try:
                    with urlopen("http://127.0.0.1:18051/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("startup")
            for script in ("compare_logits.py", "measure.py"):
                subprocess.run(
                    [sys.executable, str(base / script), layout],
                    check=True,
                    timeout=240,
                )
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGTERM)
                    server.wait(timeout=20)
            time.sleep(4)
