# SG (SSM/gate split) scripts

- `smoke_sg.py`: in-container smoke and regression test for the split on branch `mmp/main` (Hazem's Dec design):
  `--mode split --tp 2|4 [--ssm S --gate G] [--rotate]` or `--mode tp`; checks the lockstep invariant (same KV-cache
  groups and `num_blocks` on every rank, non-None reorder threshold), repeat agreement within bf16 noise, and
  `--compare A B` for first-token agreement between modes.
- E2 close-out (fix validation and the clean AIPerf re-measurement) is specified in `docs/PLAN.md` section 7; its
  scripts land here when it runs.

- `pull.sh`: one-command host update (repo + `vllm_fork` submodule) that says whether kernel sources changed and a
  `build_vllm.sh` run is needed; Python changes are live in `mmp-sg` without it.
- `microbench_layer.py`, `model_hazem_layout.py`: per-layer primitive timings (CUDA graphs, vLLM communicators) and the
  layout model built on them (see `docs/sg_one_collective_design.md` section 9, `docs/hazem_code_map.md` 1.5).
