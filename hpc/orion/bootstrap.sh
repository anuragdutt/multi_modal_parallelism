#!/usr/bin/env bash
# One-time, idempotent setup of the SG development environment on the SBU AI cluster (login node ai-slurm01):
#   bash hpc/orion/bootstrap.sh
# Installs: uv, Python 3.12 venv ~/mmp-venv with torch 2.11 (cu126: CUDA 13 dropped Volta, the cluster toolchain is
# cuda/12.6), vLLM's runtime and build dependencies, Rust (vLLM's tool-parser extension), the NVML user-space library
# matching the GPU nodes' kernel module, the AIPerf client venv, and a ~/.bashrc block that sources scripts/sg/env.sh
# inside Slurm jobs. Then build vLLM once inside the GPU hold job:  bash hpc/orion/build.sh
set -euo pipefail
REPO=${REPO:-$HOME/multi_modal_parallelism}; VENV=${VENV:-$HOME/mmp-venv}; UV=$HOME/.local/bin/uv; NODE=${NODE:-orion}
mkdir -p ~/logs
echo "== 1/7 uv"; [ -x "$UV" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" INSTALLER_NO_MODIFY_PATH=1 sh >/dev/null
echo "== 2/7 repo + vLLM fork"; [ -d "$REPO/.git" ] || git clone -q https://github.com/anuragdutt/multi_modal_parallelism.git "$REPO"
git -C "$REPO" submodule sync -q; git -C "$REPO" submodule update --init --depth 1 vllm_fork >/dev/null
echo "== 3/7 venv + torch cu126 + vLLM dependencies"; "$UV" python install 3.12 >/dev/null 2>&1 || true; [ -d "$VENV" ] || "$UV" venv --python 3.12 "$VENV" >/dev/null
"$UV" pip install -q --python "$VENV/bin/python" --extra-index-url https://download.pytorch.org/whl/cu126 \
  "torch==2.11.0" "torchvision==0.26.0" "torchaudio==2.11.0" -r "$REPO/vllm_fork/requirements/common.txt" \
  "numba==0.65.0" "nvtx==0.2.15" "nvidia-cudnn-frontend>=1.19.1" "fastsafetensors>=0.3.2" "transformers==5.12.1" "huggingface_hub==1.21.0" \
  "cmake>=3.26.1" ninja "packaging>=24.2" "setuptools>=77.0.3,<81" "setuptools-scm>=8" "setuptools-rust>=1.9" wheel jinja2 regex \
  pip pytest pyyaml pandas tblib "huggingface_hub[cli]" "flashinfer-python==0.6.13"
echo "== 4/7 rust"; [ -x ~/.cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path >/dev/null
echo "== 4b/7 protoc (vLLM's Rust server crate; the cluster has no protobuf compiler)"
if [ ! -x ~/.local/bin/protoc ]; then
  d=$(mktemp -d); curl -sL -o "$d/protoc.zip" https://github.com/protocolbuffers/protobuf/releases/download/v29.3/protoc-29.3-linux-x86_64.zip
  "$VENV/bin/python" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$d/protoc.zip" "$d/out"
  mkdir -p ~/.local/bin ~/.local/include; install -m 755 "$d/out/bin/protoc" ~/.local/bin/protoc; cp -r "$d/out/include/google" ~/.local/include/; rm -rf "$d"
fi
echo "== 5/7 NVML library matching the GPU nodes' kernel module"
JOB=$(squeue -h -u "$USER" -w "$NODE" -t R -o %i | head -1)
KMOD=${KMOD:-$([ -n "$JOB" ] && srun --jobid="$JOB" --overlap --input=none -N1 -n1 bash -c "grep -oE 'Kernel Module +[0-9.]+' /proc/driver/nvidia/version" 2>/dev/null | awk '{print $NF}' || true)}
if [ -z "$KMOD" ]; then echo "   no running job on $NODE: skipped (rerun with KMOD=<driver version> or once the hold job runs)"
elif [ -f ~/nvml-$KMOD/lib/libnvidia-ml.so.1 ]; then echo "   ~/nvml-$KMOD present"
else
  f=NVIDIA-Linux-x86_64-$KMOD.run; d=$(mktemp -d); mkdir -p ~/nvml-$KMOD/{bin,lib}
  curl -sL -o "$d/$f" "https://us.download.nvidia.com/XFree86/Linux-x86_64/$KMOD/$f" && sh "$d/$f" --extract-only --target "$d/nv" >/dev/null
  cp "$d/nv/libnvidia-ml.so.$KMOD" ~/nvml-$KMOD/lib/ && ln -sf "libnvidia-ml.so.$KMOD" ~/nvml-$KMOD/lib/libnvidia-ml.so.1 && cp "$d/nv/nvidia-smi" ~/nvml-$KMOD/bin/
  rm -rf "$d"; echo "   installed ~/nvml-$KMOD (library + nvidia-smi)"
fi
echo "== 6/7 AIPerf client venv"; MMP_MODE=local bash "$REPO/scripts/sg/setup_client.sh"
echo "== 7/7 shell"; if ! grep -q ">>> mmp" ~/.bashrc; then cat >> ~/.bashrc <<'RC'
# >>> mmp (multi_modal_parallelism dev environment; hpc/orion/bootstrap.sh) >>>
alias mmp='source "$HOME/multi_modal_parallelism/scripts/sg/env.sh"'
if [ -n "${SLURM_JOB_ID:-}" ] && [ -f "$HOME/multi_modal_parallelism/scripts/sg/env.sh" ]; then source "$HOME/multi_modal_parallelism/scripts/sg/env.sh"; fi
# <<< mmp <<<
RC
echo "   added the mmp block to ~/.bashrc"; else echo "   ~/.bashrc already has the mmp block"; fi
echo "bootstrap done: venv $VENV | repo $REPO | next: bash $REPO/hpc/orion/build.sh (first build ~1 h inside the hold job)"
