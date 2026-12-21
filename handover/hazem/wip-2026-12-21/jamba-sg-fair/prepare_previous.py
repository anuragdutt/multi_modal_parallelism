"""Make an isolated Jamba reference using the previous local vLLM source."""

import shutil
import subprocess
from pathlib import Path

commit = "55ce7fbc3c8dcb1c94c0254c54af14d65f9ca611"
checkout = Path("/vllm")
dest = Path(__file__).resolve().parent / "original"
if dest.exists():
    raise FileExistsError(f"Use a new output directory. {dest} already exists.")
# Keep the installed native extensions and generated version metadata.
shutil.copytree(
    checkout / "vllm",
    dest / "vllm",
    symlinks=True,
    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "sg_projection.py"),
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=checkout)


for path in (
    git("diff", "--diff-filter=M", "--name-only", commit, "--", "vllm")
    .decode()
    .splitlines()
):
    target = dest / path
    if not target.is_file() or target.is_symlink():
        raise RuntimeError(f"Unexpected source tree change at {path}")
    target.write_bytes(git("show", f"{commit}:{path}"))
text = (dest / "vllm/model_executor/layers/mamba/mamba_sg.py").read_text()
assert "all_to_all_single" in text and "ReduceOp.PRODUCT" not in text
