"""Time matched waves of separate HTTP requests. No logprob collection here."""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import aiohttp

layout = sys.argv[1]
base = Path(__file__).resolve().parent
model = "ai21labs/Jamba-v0.1"
counts = [1, 2, 4, 8, 16, 32]
inputs = 128
outputs = 16
repeats = 5
url = "http://127.0.0.1:18051/v1/completions"
prompts = json.loads((base / "inputs.json").read_text())


def payload(i):
    return dict(
        model=model,
        prompt=prompts[i]["ids"],
        temperature=0,
        ignore_eos=True,
        max_tokens=outputs,
        return_token_ids=True,
    )


async def batch(session, concurrency, index):
    async def send(data):
        async with session.post(url, json=data) as response:
            item = await response.json()
            assert response.status == 200, (response.status, str(item)[:200])
            assert (
                item["usage"]["prompt_tokens"],
                item["usage"]["completion_tokens"],
            ) == (inputs, outputs)
            tokens = item["choices"][0]["token_ids"]
            assert len(tokens) == outputs
            return tokens

    jobs = [send(payload(i)) for i in range(index, index + concurrency)]
    start = time.perf_counter()
    ids = await asyncio.gather(*jobs)
    elapsed = time.perf_counter() - start
    return dict(
        ms=1000 * elapsed, tokens_per_second=outputs * concurrency / elapsed, ids=ids
    )


async def run():
    data = dict(
        layout=layout,
        model=model,
        isl=inputs,
        osl=outputs,
        repetitions=repeats,
        warmups=1,
        waves={},
    )
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180)
    ) as session:
        start = 0
        for c in counts:
            await batch(session, c, start)
            start += c
            rows = []
            for _ in range(repeats):
                rows.append(await batch(session, c, start))
                start += c
            med = statistics.median(r["ms"] for r in rows)
            rate = statistics.median(r["tokens_per_second"] for r in rows)
            print(layout, c, round(med, 2), round(rate, 2), flush=True)
            data["waves"][str(c)] = dict(
                wave_ms=med, tokens_per_second=rate, samples=rows
            )
            (base / f"{layout}-timing.json").write_text(
                json.dumps(data, indent=2) + "\n"
            )


asyncio.run(run())
