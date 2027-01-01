"""Stage Tape's fixed set of data files. Never copy binaries or unpack untrusted paths."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from compat import ARCHIVES
from monitor import digest, download, unpack
from release import ARCHIVE, LICENSE, MODEL_ID, prepare, unique_fields

FILES = ["en-ru-uk.tzf", "silero_vad.onnx", "tinylid.bin", "segment.onnx", "speaker.onnx",
         "echo.onnx", "nemotron-q8.gguf", "redimnet2-b2.onnx"]
NOTICES = ["TinyASR-LICENSE", "Apache-2.0-LICENSE", "FastAEC-NOTICE", "Pyannote-LICENSE",
           "Nemotron-LICENSE", "Nemotron-NOTICE", "ReDimNet2-LICENSE"]


def check_pins(catalog, pins):
    if (catalog["schema"] != 1 or catalog["api"] != 10 or type(catalog["version"]) is not int
            or catalog["version"] < 2 or [r["name"] for r in catalog["files"]] != FILES):
        raise ValueError("unapproved schema or asset list")
    if len(pins) != len(FILES) or {s["file"] for s in pins} != set(FILES):
        raise ValueError("wrong source registry")
    by_name = {s["file"]: s for s in pins}
    for r in catalog["files"]:
        if r["sha256"] != by_name[r["name"]]["sha256"] or not 0 < r["size"] < 160 * 1024**2:
            raise ValueError("source/catalog mismatch")


def stage(out, seed, local):
    source = Path("sources.json")
    pins = json.loads(source.read_text(), object_pairs_hook=unique_fields)["sources"]
    catalog = json.loads(Path("catalog.json").read_text(), object_pairs_hook=unique_fields)
    check_pins(catalog, pins)
    name, expected, prefix, _ = ARCHIVES["darwin"]
    out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if seed is None:
            seed = tmp / name
            seed.write_bytes(download(f"https://github.com/region23/tape/releases/download/v0.1.8/{name}", 220_000_000))
        if digest(seed.read_bytes()) != expected:
            raise ValueError("unverified seed archive")
        with zipfile.ZipFile(seed) as z:
            for file in NOTICES:
                (out / file).write_bytes(z.read(prefix + ".speech/" + file))
            (out / "THIRD_PARTY.md").write_bytes(z.read(prefix + "THIRD_PARTY.md"))
            for entry in catalog["files"]:
                file = entry["name"]
                if file == FILES[0]:
                    if local:
                        blob = (local / file).read_bytes()
                        license_data = (local / LICENSE).read_bytes()
                    else:
                        prepare(source, tmp / "tiny", MODEL_ID)
                        blob = unpack((tmp / "tiny" / ARCHIVE).read_bytes(), {"format": "gzip"})
                        license_data = (tmp / "tiny" / LICENSE).read_bytes()
                    pin = next(r for r in pins if r["id"] == MODEL_ID)
                    if digest(license_data) != pin["license_sha256"] or not blob.startswith(b"TZF3"):
                        raise ValueError("unexpected license or format")
                    (out / LICENSE).write_bytes(license_data)
                else:
                    # Seven previously shipped models, including Tape's reviewed ONNX export.
                    # Changing a pin fails closed until its new artifact is explicitly integrated.
                    blob = z.read(prefix + ".speech/" + file)
                if digest(blob) != entry["sha256"] or len(blob) != entry["size"]:
                    raise ValueError(f"unapproved weights: {file}")
                (out / file).write_bytes(blob)
    for name in ("sources.json", "catalog.json", "Silero-LICENSE"):
        (out / name).write_bytes(Path(name).read_bytes())
    # Keep the attribution from the original distribution, updating only the TinyASR revision.
    path = out / "THIRD_PARTY.md"
    path.write_text(path.read_text().replace("c3d8df9b27118436ae9df41742723c4b245c2f48",pin["revision"]))
    sums = "".join(f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_text(sums)
    print("models-" + str(catalog["version"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("bundle-out"))
    parser.add_argument("--seed", type=Path, help="verified original macOS Tape 0.1.8 ZIP")
    parser.add_argument("--local", type=Path, help="offline TinyASR weights + license folder")
    args = parser.parse_args()
    stage(args.out, args.seed, args.local)
