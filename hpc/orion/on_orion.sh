#!/usr/bin/env bash
# Run a command inside the running GPU hold job on orion, from the login node (or through ssh from etracker1):
#   bash hpc/orion/on_orion.sh nvidia-smi
#   bash hpc/orion/on_orion.sh bash scripts/sg/prompt_check.sh
# The working directory is the repo and scripts/sg/env.sh is sourced. `ssh ai-orion` from etracker1 is the interactive
# equivalent (its RemoteCommand attaches a login shell to the same job, which sources env.sh through ~/.bashrc).
set -euo pipefail
NODE=${NODE:-orion}
JOB=${JOB:-$(squeue -h -u "$USER" -w "$NODE" -t R -o %i | head -1)}
[ -n "$JOB" ] || { echo "no running job of yours on $NODE; submit the hold job first (hpc/orion/README.md)"; exit 1; }
exec srun --jobid="$JOB" --overlap --export=ALL -N1 -n1 ${SRUN_OPTS:-} bash -l -c 'source "$HOME/multi_modal_parallelism/scripts/sg/env.sh"; cd "$MMP_ROOT"; exec "$@"' _ "$@"
