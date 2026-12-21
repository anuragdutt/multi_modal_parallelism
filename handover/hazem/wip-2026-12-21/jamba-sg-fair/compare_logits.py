"""Capture raw logits from identical validation calls to each server."""

import json
import sys
from pathlib import Path
from urllib import error, request

import numpy as np

layout = sys.argv[1]
base = Path(__file__).resolve().parent
prompts = [
    "The capital of Germany is",
    "In the morning, the river",
    "The mathematician explained the proof and then wrote on the board",
    "In a surprising discovery, scientists found",
]
sample = dict(
    model="ai21labs/Jamba-v0.1",
    prompt=prompts,
    max_tokens=4,
    temperature=0,
    ignore_eos=True,
    return_tokens_as_token_ids=True,
    return_token_ids=True,
    logprobs=65536,
)
req = request.Request(
    "http://127.0.0.1:18051/v1/completions",
    data=json.dumps(sample).encode(),
    headers={"Content-Type": "application/json"},
)
try:
    data = json.load(request.urlopen(req, timeout=120))
except error.HTTPError as ex:
    print(ex.read()[:1200])
    raise
ids = []
rows = []
for choice in sorted(data["choices"], key=lambda ch: ch["index"]):
    ids.append(choice["token_ids"])
    rows.append([])
    for scores in choice["logprobs"]["top_logprobs"]:
        assert len(scores) == 65536, (len(scores), list(scores)[:3])
        row = np.full(65536, np.nan, dtype=np.float32)
        for key, value in scores.items():
            row[int(key.split(":")[-1])] = value
        assert np.isfinite(row).all() and row.min() > -9999
        rows[-1].append(row)
logits = np.asarray(rows)
ids = np.array(ids)
assert logits.shape == (4, 4, 65536)
np.savez_compressed(base / f"{layout}.npz", logits=logits, ids=ids)
result = dict(request=sample, ids=ids.tolist(), shape=list(logits.shape))
print(result)
(base / f"{layout}-accuracy.json").write_text(json.dumps(result, indent=2) + "\n")
