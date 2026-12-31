#!/usr/bin/env python3
"""Stage a deterministic, unsigned release from a reviewed sources.json pin.

The workflow handles review, attestation and publication. This script never
changes the source registry, selects a newer revision or uploads anything.
"""

import argparse
import gzip
import hashlib
import json
import re
import tempfile
import urllib.request
import zlib
from pathlib import Path
from urllib.parse import urlsplit


MODEL_ID = "tinyasr-ru-it"
ARCHIVE = "en-ru-uk.tzf.gz"
LICENSE = "TinyASR-RU-IT-LICENSE"
ORIGIN = {
    "provider": "huggingface",
    "repo": "alesha-pro/TinyASR-RU-IT",
    "path": ARCHIVE,
    "license_path": "LICENSE",
    "format": "gzip",
    "file": "en-ru-uk.tzf",
}
MODEL_LIMIT = 64 * 1024 * 1024
LICENSE_LIMIT = 256 * 1024


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_pin(path, model_id):
    if model_id != MODEL_ID:
        raise ValueError("only tinyasr-ru-it has a release integration test")
    registry = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    if (not isinstance(registry, dict) or type(registry.get("schema")) is not int
            or registry["schema"] != 1 or not isinstance(registry.get("sources"), list)
            or not all(isinstance(item, dict) for item in registry["sources"])):
        raise ValueError("expected sources.json schema 1")
    candidates = [s for s in registry["sources"] if s.get("id") == model_id]
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one {model_id} pin")
    pin = candidates[0]
    for key, value in ORIGIN.items():
        if pin.get(key) != value:
            raise ValueError(f"unexpected {key} for {model_id}")
    for key in ("revision", "source_sha256", "sha256", "license_sha256"):
        value = pin.get(key)
        length = 40 if key == "revision" else 64
        if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{length}}}", value):
            raise ValueError(f"invalid {key}")
    return pin


class HubRedirects(urllib.request.HTTPRedirectHandler):
    """Keep redirects on HTTPS and Hugging Face's download hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = target.hostname or ""
        if (target.scheme != "https" or target.username is not None
                or target.port not in (443, None)
                or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("unexpected download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify_stream(reader, expected, limit, label, writer=None):
    digest = hashlib.sha256()
    size = 0
    while chunk := reader.read(1024 * 1024):
        size += len(chunk)
        if size > limit:
            raise ValueError(f"{label} exceeds size limit")
        digest.update(chunk)
        if writer is not None:
            writer.write(chunk)
    if not size or digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return size


def stage_file(path, url, local, expected, limit):
    if local is None:
        source = urllib.request.build_opener(HubRedirects).open(url, timeout=60)
    else:
        source = local.open("rb")
    with source, path.open("xb") as target:
        return verify_stream(source, expected, limit, path.name, target)


def prepare(sources, out, model_id, archive=None, license_file=None):
    if (archive is None) != (license_file is None):
        raise ValueError("offline mode requires both --archive and --license")
    pin = read_pin(sources, model_id)
    tag = f"{model_id}-{pin['sha256'][:12]}"
    upstream = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}"
    base = f"https://github.com/region23/tape-models/releases/download/{tag}"
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("output must be a new or empty directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "assets"
        stage.mkdir()
        license_size = stage_file(stage / LICENSE, f"{upstream}/LICENSE", license_file,
                                  pin["license_sha256"], LICENSE_LIMIT)
        archive_size = stage_file(stage / ARCHIVE, f"{upstream}/{ARCHIVE}", archive,
                                  pin["source_sha256"], MODEL_LIMIT)
        # Check the compressed digest before expanding any input. The original
        # gzip, not a local recompression, is the asset that clients receive.
        with gzip.open(stage / ARCHIVE, "rb") as stream:
            if not stream.peek(4).startswith(b"TZF3"):
                raise ValueError("expected a TinyASR TZF3 model")
            size = verify_stream(stream, pin["sha256"], MODEL_LIMIT, pin["file"])
        model = {
            "id": model_id,
            **ORIGIN,
            "revision": pin["revision"],
            "sha256": pin["sha256"],
            "size": size,
            "url": f"{base}/{ARCHIVE}",
            "source_sha256": pin["source_sha256"],
            "source_size": archive_size,
            "license_file": LICENSE,
            "license_url": f"{base}/{LICENSE}",
            "license_sha256": pin["license_sha256"],
            "license_size": license_size,
        }
        catalog = {"schema": 1, "tag": tag, "models": [model]}
        payload = (json.dumps(catalog, indent=2, sort_keys=True) + "\n").encode()
        (stage / "models.json").write_bytes(payload)
        checksums = {
            ARCHIVE: pin["source_sha256"],
            LICENSE: pin["license_sha256"],
            "models.json": hashlib.sha256(payload).hexdigest(),
        }
        lines = "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
        (stage / "SHA256SUMS").write_bytes(lines.encode())
        stage.replace(out)
    return tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("sources.json"))
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--id", required=True, help="reviewed model ID")
    parser.add_argument("--archive", type=Path, help="offline copy of en-ru-uk.tzf.gz")
    parser.add_argument("--license", type=Path, help="offline copy of the upstream LICENSE")
    args = parser.parse_args()
    try:
        tag = prepare(args.sources, args.out, args.id, args.archive, args.license)
    except (OSError, EOFError, ValueError, zlib.error) as error:
        parser.exit(1, f"release preparation failed: {error}\n")
    print(tag)


if __name__ == "__main__":
    main()
