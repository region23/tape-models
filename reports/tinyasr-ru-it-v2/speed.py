#!/usr/bin/env python3
"""Compare tape-asr wall time on one continuous track of 24 synthetic mixed phrases."""
import argparse, hashlib, json, statistics, subprocess, time, wave
from pathlib import Path


def data(test_dir):
    blocks = []
    for i in range(24):
        with wave.open(str(test_dir / f"{i}.wav")) as sample:
            if sample.getparams()[:3] != (1, 2, 16000):
                raise ValueError("Expected 16 kHz mono PCM16")
            blocks.append(sample.readframes(sample.getnframes()))
    return b"".join(blocks)


def bench(base, candidate, samples, n=8):
    pcm = data(samples)
    seconds = len(pcm) / 32000
    runtimes = {"base": base, "candidate": candidate}
    times = {key: [] for key in runtimes}
    print(json.dumps({"duration": seconds, "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                      "tape_asr_sha256": hashlib.sha256((base / "tape-asr").read_bytes()).hexdigest()}))
    for j in range(n + 1):
        for key in (["base", "candidate"] if j % 2 == 0 else ["candidate", "base"]):
            cmd = [base / "tape-asr", runtimes[key] / "en-ru-uk.tzf", base / "silero_vad.onnx", "ru"]
            start = time.perf_counter()
            result = subprocess.run(cmd, input=pcm, check=True, stdout=subprocess.PIPE, timeout=120)
            elapsed = time.perf_counter() - start
            if not result.stdout:
                raise ValueError("Empty transcript")
            if j:
                times[key].append(elapsed)
            print(json.dumps({"round": j, "runtime": key, "wall_time": elapsed,
                              "output_sha256": hashlib.sha256(result.stdout).hexdigest()}), flush=True)
    medians = {k: statistics.median(v) for k, v in times.items()}
    print(json.dumps({"medians": medians, "percent_change": (medians["candidate"] / medians["base"] - 1) * 100}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "samples"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    bench(args.base, args.candidate, args.samples)
