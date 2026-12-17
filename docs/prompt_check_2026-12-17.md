# Prompt check through the server/client path, 2026-12-17

Setup: `vllm serve` inside `mmp-sg` (editable vLLM from `vllm_fork` @ `mmp/main`, Hazem's Dec design), host port 8001, two prompts to
`/v1/completions`, greedy, 48 max tokens, eager mode, `NCCL_P2P_DISABLE=1` (see `docs/dev_workflow.md`). Driver:
`scripts/sg/prompt_check.sh`; raw outputs in `results/bench/prompt_check_*.md` / `.jsonl`. Layouts: `tp4` = stock TP 4;
`split2p2` = 2 SSM + 2 gate ranks; `split2p2rot` = the same with per-layer role rotation.

| model | tp4 | split2p2 | split2p2rot | split vs TP outputs |
|---|---|---|---|---|
| `state-spaces/mamba-2.8b-hf` | served, both prompts answered | served, both prompts answered | served, both prompts answered | prompt 1: first 8 tokens identical, then the greedy paths diverge (bf16, different reduction order); prompt 2: identical; the two split layouts agree with each other |
| `ai21labs/Jamba-v0.1` | served, both prompts answered | served, both prompts answered | served, both prompts answered | identical text on both prompts across all three layouts |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | served, both prompts answered | rejected (allow-list) | not attempted (same guard) | split rejected by design: Mamba-2 hybrid is outside the Mamba-1/Jamba allow-list |
| `Qwen/Qwen3.5-35B-A3B` | served, both prompts answered | rejected (allow-list) | not attempted (same guard) | split rejected by design: GDN hybrid is outside the allow-list |

Startup times (eager, weights from the NFS cache): Mamba-2.8B 30-41 s; Jamba-v0.1 244 s cold, 35 s warm; Nemotron 245 s; Qwen3.5 341 s.

Outputs for prompt 1 (`The capital of France is`), first 60 characters:

- `state-spaces/mamba-2.8b-hf` / tp4: " Paris, which is also the capital of the country.\n\nThe capit"
- `state-spaces/mamba-2.8b-hf` / split2p2: " Paris, which is also the capital of the region of \u00cele-de-Fr"
- `state-spaces/mamba-2.8b-hf` / split2p2rot: " Paris, which is also the capital of the region of \u00cele-de-Fr"
- `ai21labs/Jamba-v0.1` / tp4: " Paris, which is also the largest city in the country.\n\nFran"
- `ai21labs/Jamba-v0.1` / split2p2: " Paris, which is also the largest city in the country.\n\nFran"
- `ai21labs/Jamba-v0.1` / split2p2rot: " Paris, which is also the largest city in the country.\n\nFran"
- `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` / tp4: " Paris.\" No extra punctuation? The sentence includes a perio"
- `Qwen/Qwen3.5-35B-A3B` / tp4: " Paris.\nThe capital of France is Paris.\nThe capital of Franc"

Nemotron and Qwen3.5 split cells returned, at engine construction:
`ValueError: Mamba SSM-gate parallelism requires a native Mamba-1 or Jamba causal language model.`
