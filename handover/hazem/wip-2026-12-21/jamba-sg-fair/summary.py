"""Check server differences, timing samples, greedy outputs and raw logits."""

import ast
import csv
import json
import re
import statistics
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent


def read(name):
    return json.loads((base / name).read_text())


def config(tag):
    t = (base / f"{tag}.log").read_text()
    cli = ast.literal_eval(re.search("non-default args: (.*)", t).group(1))
    return dict(
        cli=cli,
        successful_posts=t.count('POST /v1/completions HTTP/1.1" 200 OK'),
        engine=[
            line.split("] ", 1)[-1]
            for line in t.splitlines()
            if any(
                w in line
                for w in (
                    "Asynchronous scheduling is",
                    "Using TRITON Unquantized MoE",
                    "Using TritonExperts MoE backend",
                    "Model loading took",
                    "Using max model len",
                    "Enforce eager set",
                    "GPU KV cache size:",
                    "Maximum concurrency for",
                    "Using FLASH_ATTN attention backend",
                )
            )
        ],
    )


tags = ["tp", "legacy", "rotated"]
settings = {t: config(t) for t in tags}
common = settings["tp"]["cli"]
expected = dict(
    enable_sg_parallel=True,
    sg_rotate_roles=True,
    tensor_parallel_gate_size=2,
    tensor_parallel_ssm_size=2,
)
for t in tags:
    assert settings[t]["cli"] == (common if t == "tp" else {**common, **expected})
    assert settings[t]["successful_posts"] == 379
(base / "server-configs.json").write_text(json.dumps(settings, indent=2) + "\n")
data = {t: read(f"{t}-timing.json") for t in tags}
prefixes = read("inputs.json")
assert len(prefixes) == len({tuple(a["ids"]) for a in prefixes}) == 378
assert all(len(a["ids"]) == 128 for a in prefixes)
assert all(
    [d[k] for k in ["isl", "osl", "warmups", "repetitions"]] == [128, 16, 1, 5]
    for d in data.values()
)


def getseq(t, c):
    return np.array([r["ids"] for r in data[t]["waves"][str(c)]["samples"]])


def measures(t, c):
    r = data[t]["waves"][str(c)]
    assert getseq(t, c).shape == (5, c, 16)
    assert len(r["samples"]) == 5
    assert statistics.median(z["ms"] for z in r["samples"]) == r["wave_ms"]
    assert abs(c * 16000 / r["wave_ms"] - r["tokens_per_second"]) < 1e-7
    return r["tokens_per_second"]


rows = []
for c in (1, 2, 4, 8, 16, 32):
    tp, old, new = (measures(t, c) for t in tags)
    matching = int(np.all(getseq("tp", c) == getseq("rotated", c), axis=-1).sum())
    row = dict(
        concurrency=c,
        tp_tokens_per_s=tp,
        previous_sg_tokens_per_s=old,
        rotated_sg_tokens_per_s=new,
        sg_vs_tp=new / tp,
        sg_vs_previous_sg=new / old,
        identical_sg_tp_sequences=matching,
        total_sequences=c * 5,
    )
    print(c, *(round(v, 3) for v in list(row.values())[1:]))
    rows.append(row)
with (base / "timings.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
accuracy = {}
for t in tags:
    x = np.load(base / f"{t}.npz")
    assert x["logits"].shape == (4, 4, 65536)
    assert np.isfinite(x["logits"]).all()
    assert (x["ids"] == x["logits"].argmax(-1)).all()
    assert read(f"{t}-accuracy.json")["request"] == read("tp-accuracy.json")["request"]
    for ref in tags[: tags.index(t)]:
        y = np.load(base / f"{ref}.npz")
        equal = x["ids"] == y["ids"]
        mask = np.ones_like(equal)
        mask[:, 1:] = equal[:, :-1].cumprod(1)
        d = x["logits"][mask].astype(np.float64) - y["logits"][mask]
        codes = np.concatenate(
            [getseq(t, c).reshape(-1, 16) for c in (1, 2, 4, 8, 16, 32)]
        )
        other = np.concatenate(
            [getseq(ref, c).reshape(-1, 16) for c in (1, 2, 4, 8, 16, 32)]
        )
        acc = dict(
            rmse=float(np.sqrt(np.mean(d * d))),
            max_abs=float(np.abs(d).max()),
            elements=d.size,
            matching_validation_tokens=int(equal.sum()),
            total_validation_tokens=equal.size,
            identical_sequences=int(np.all(codes == other, axis=1).sum()),
            matching_first_tokens=int((codes[:, 0] == other[:, 0]).sum()),
            total_sequences=len(codes),
            distinct_sequences=len(np.unique(codes, axis=0)),
        )
        accuracy[f"{t}_vs_{ref}"] = acc
if (base / "tp-repeat.npz").is_file():
    ref = np.load(base / "tp.npz")
    repeat = np.load(base / "tp-repeat.npz")
    same = ref["ids"] == repeat["ids"]
    comparable = np.ones_like(same)
    comparable[:, 1:] = same[:, :-1].cumprod(1)
    delta = ref["logits"][comparable].astype(np.float64) - repeat["logits"][comparable]
    accuracy["tp_vs_earlier_tp"] = dict(
        rmse=float(np.sqrt(np.mean(delta**2))),
        max_abs=float(np.abs(delta).max()),
        elements=delta.size,
        matching_validation_tokens=int(same.sum()),
        total_validation_tokens=same.size,
    )
print(accuracy)
(base / "comparison.json").write_text(
    json.dumps(dict(timings=rows, accuracy=accuracy), indent=2) + "\n"
)
