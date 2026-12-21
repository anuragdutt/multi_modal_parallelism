"""Make deterministic 128-token prompt slices of the local vLLM documentation."""

import json
import random
from pathlib import Path

from tokenizers import Tokenizer

rng = random.Random(701)
root = Path("/vllm/docs")
tokenizer = Tokenizer.from_file(
    str(
        next(
            Path(
                "/tmp/huggingface-cache/hub/models--ai21labs--Jamba-v0.1/snapshots"
            ).glob("*/tokenizer.json")
        )
    )
)
slices = {}
for file in sorted(root.rglob("*.md")):
    tokens = tokenizer.encode(file.read_text(), add_special_tokens=False).ids
    for i in range(rng.randrange(128), len(tokens) - 127, 128):
        seq = tuple(tokens[i : i + 128])
        slices.setdefault(seq, (str(file.relative_to(root)), i))
keys = list(slices)
rng.shuffle(keys)
items = [
    dict(source=slices[x][0], offset=slices[x][1], ids=list(x)) for x in keys[:378]
]
assert len(items) == 378
print(
    len(items),
    len({x["source"] for x in items}),
    len({tuple(x["ids"][-16:]) for x in items}),
)
Path(__file__).with_name("inputs.json").write_text(json.dumps(items))
