#!/usr/bin/env python3
"""Exercise the actual Tape ASR adapter on paired synthetic PCM from a pinned public release."""
import argparse
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from monitor import digest, download, unpack, MAX_BYTES

ARCHIVES = {
    "darwin": ("Tape-0.1.8.zip", "09eb9b5c9ddc43e56c35c7c5d3f0ad166bf9894be0addd81dcc736a17b5a5111",
               "Tape.app/Contents/Resources/", ["tape-asr", "libonnxruntime.1.20.1.dylib", "libsherpa-onnx-c-api.dylib"]),
    "win32": ("Tape-0.1.8-windows-x64.zip", "b064f5175782cb77b30ac39b07391348e030d8a714adde95ae2446d8bc292ca8",
              "", ["tape-asr.exe", "onnxruntime.dll", "onnxruntime_providers_shared.dll", "sherpa-onnx-c-api.dll"]),
}
FIXTURES = {"mic": "проект", "remote": "вторник", "silence": None}
BUNDLED = "93a098c8826cf91c36ecdcfb8b07a8687be23bdf7b69c4073edfa012b9924e36"


def pin(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["sources"]
    model, = [r for r in rows if r["id"] == "tinyasr-ru-it"]
    if (model["repo"] != "alesha-pro/TinyASR-RU-IT" or model["format"] != "gzip"
            or model["path"] != "en-ru-uk.tzf.gz" or not re.fullmatch("[0-9a-f]{40}", model["revision"])):
        raise ValueError("unexpected TinyASR source")
    return model


def model_bytes(row, bundled, local=None):
    if row["sha256"] == BUNDLED and local is None:
        raw = bundled
    else:
        url = f"https://huggingface.co/alesha-pro/TinyASR-RU-IT/resolve/{row['revision']}/en-ru-uk.tzf.gz"
        archive = local.read_bytes() if local else download(url, MAX_BYTES)
        if digest(archive) != row["source_sha256"]:
            raise ValueError("wrong TinyASR archive hash")
        raw = unpack(archive, row)
    if digest(raw) != row["sha256"]:
        raise ValueError("wrong TinyASR model hash")
    return raw


def validate(output, marker, seconds):
    words = []
    last = 0
    for line in output.decode("utf-8").splitlines():
        for word in json.loads(line):
            start, end = word["start"], word["end"]
            if not (math.isfinite(start) and math.isfinite(end) and last <= start <= end <= seconds + 0.1):
                raise ValueError("invalid timestamps")
            last = start
            words.append(word["text"])
    text = " ".join(words).casefold()
    if (not marker and words) or (marker and marker not in text):
        raise ValueError(f"missing synthetic marker {marker!r} or unexpected speech")
    return len(words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--candidate-gz", type=Path)
    args = parser.parse_args()
    name, expected, prefix, helpers = ARCHIVES[sys.platform]
    url = f"https://github.com/region23/tape/releases/download/v0.1.8/{name}"
    payload = args.zip.read_bytes() if args.zip else download(url, 220_000_000)
    if digest(payload) != expected:
        raise ValueError("unverified Tape runtime")
    with tempfile.TemporaryDirectory() as tmp, ZipFile(io.BytesIO(payload)) as z:
        work = Path(tmp)
        for file in helpers + ["silero_vad.onnx"]:
            (work / file).write_bytes(z.read(prefix + ".speech/" + file))
        binary = work / helpers[0]
        binary.chmod(0o700)
        bundled = z.read(prefix + ".speech/en-ru-uk.tzf")
        for label, src, local in [("baseline", args.baseline, None), ("candidate", args.candidate, args.candidate_gz)]:
            row = pin(src)
            weights = work / "en-ru-uk.tzf"
            weights.write_bytes(model_bytes(row, bundled, local))
            print(label, row["sha256"])
            for key, marker in FIXTURES.items():
                pcm = bytes(96000) if key == "silence" else z.read(prefix + f"fixtures/{key}.pcm")
                result = subprocess.run([binary, weights, work / "silero_vad.onnx", "ru"], cwd=work,
                                        input=pcm, capture_output=True, timeout=90, check=True)
                count = validate(result.stdout, marker, len(pcm) / 32000)
                print(label, key, count, "words; timestamps OK")


if __name__ == "__main__":
    main()
