#!/bin/bash -l
# GPU hold job on orion: keeps the 4 V100s allocated so `ssh ai-orion` can attach (its RemoteCommand runs
# `srun --overlap --pty bash -l` into the running job). Same pattern as the Dec 2026 chain (sbatch --wrap "sleep 7d"),
# with more CPUs and memory than Slurm's per-GPU defaults (8 CPUs / 62.5 GB), which are tight for a TP-4 vLLM server
# plus the AIPerf client. Chain the next one with:  sbatch --dependency=afterany:<jobid> hpc/orion/hold.sbatch
#SBATCH -J v100x4
#SBATCH -p defq
#SBATCH -w orion
#SBATCH --gres=gpu:4
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 7-00:00:00
#SBATCH -o %x_%j.out
sleep 7d
