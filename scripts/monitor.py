#!/usr/bin/env python3
"""Compare public model artifacts to the approved pins. No extraction to disk or model loading."""
import argparse
import bz2
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import urllib.error
import urllib.request
import zlib
from http.client import HTTPException
from pathlib import Path
from urllib.parse import quote, urlsplit

MAX_BYTES = 160 * 1024 * 1024
MAX_METADATA = 8 * 1024 * 1024
MAX_LICENSE = 1024 * 1024
HOSTS = {
    "huggingface.co", "api.github.com", "github.com", "raw.githubusercontent.com",
    "media.githubusercontent.com", "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
}


def check_url(url):
    u = urlsplit(url)
    if (u.scheme != "https" or u.port not in (443, None) or u.username is not None
            or not u.hostname or not (u.hostname in HOSTS or u.hostname.endswith(".hf.co"))):
        raise ValueError("unapproved download URL or redirect")


class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_limited(stream, limit):
    data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError(f"empty artifact or exceeded {limit} bytes")
    return data


def download(url, limit):
    check_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "tape-models-monitor/1"})
    token = os.environ.get("GITHUB_TOKEN")
    if token and urlsplit(url).hostname == "api.github.com":
        # Never forward credentials through a redirect, including to a GitHub CDN.
        request.add_unredirected_header("Authorization", "Bearer " + token)
    with urllib.request.build_opener(Redirects()).open(request, timeout=60) as response:
        if response.status != 200 or response.headers.get_content_type() == "text/html":
            raise ValueError("unexpected download response")
        size = response.headers.get("Content-Length")
        if size and int(size) > limit:
            raise ValueError(f"download exceeds {limit} bytes")
        data = read_limited(response, limit)
        if size and len(data) != int(size):
            raise ValueError("incomplete download")
        return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unpack(data, source):
    if not data or len(data) > MAX_BYTES or data.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError("empty, oversized or unresolved Git LFS artifact")
    if source["format"] == "raw":
        return data
    if source["format"] == "gzip":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            return read_limited(stream, MAX_BYTES)
    if source["format"] == "tar.bz2":
        # Bound the entire expanded tar, including unrelated entries, before parsing it.
        with bz2.BZ2File(io.BytesIO(data)) as stream:
            archive = read_limited(stream, MAX_BYTES)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            member = exactly_one(tar, lambda f: f.name == source["member"])
            if not member.isfile() or member.issparse() or member.size > MAX_BYTES:
                raise ValueError("expected a regular model file in tar")
            with tar.extractfile(member) as stream:
                return read_limited(stream, MAX_BYTES)
    raise ValueError("unknown packaging format")


def exactly_one(items, match):
    selected = [item for item in items if match(item)]
    if len(selected) != 1:
        raise ValueError("expected exactly one matching artifact")
    return selected[0]


def fetch(source):
    """Resolve the current default branch or release, then read the exact tracked file."""
    provider, repo, path = source["provider"], source["repo"], source["path"]
    api = "https://api.github.com/repos/" + repo
    extra = {}
    expected = size = None
    if provider == "github-release":
        tag = source.get("watch_tag")
        suffix = "tags/" + quote(tag, safe="") if tag else "latest"
        release = json.loads(download(f"{api}/releases/{suffix}", MAX_METADATA))
        revision = release["tag_name"]
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", revision) or (tag and revision != tag):
            raise ValueError("unexpected release tag")
        item = exactly_one(release["assets"], lambda f: f["name"] == path)
        url = f"https://github.com/{repo}/releases/download/{revision}/{quote(path)}"
        if item["browser_download_url"].lower() != url.lower() or item["state"] != "uploaded":
            raise ValueError("unexpected release asset URL or state")
        extra["asset_id"] = int(item["id"])
        size = item["size"]
        if item.get("digest"):
            algorithm, expected = item["digest"].split(":", 1)
            if algorithm != "sha256":
                raise ValueError("unsupported release digest")
    else:
        if provider == "huggingface":
            meta = json.loads(download(f"https://huggingface.co/api/models/{repo}?blobs=true", MAX_METADATA))
            revision = meta["sha"]
            item = exactly_one(meta["siblings"], lambda f: f["rfilename"] == path)
            size = item.get("size")
            if item.get("lfs"):
                expected = item["lfs"]["sha256"]
                size = item["lfs"]["size"]
            base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        elif provider == "github":
            revision = json.loads(download(f"{api}/commits?per_page=1", MAX_METADATA))[0]["sha"]
            base = f"https://raw.githubusercontent.com/{repo}/{revision}/"
        else:
            raise ValueError("unknown provider")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("expected a full source commit SHA")
        url = base + quote(path)
        if "license_path" in source:
            license_url = base + quote(source["license_path"])
            checksum = digest(download(license_url, MAX_LICENSE))
            extra.update(license_path=source["license_path"], license_url=license_url,
                         license_sha256=checksum, license_changed=checksum != source["license_sha256"])

    if size is not None and not 0 < size <= MAX_BYTES:
        raise ValueError("invalid upstream asset size")
    # A matching SHA-256 from the release API or HF LFS avoids downloading large unchanged files.
    if expected and expected == source["source_sha256"]:
        return revision, url, None, extra
    data = download(url, MAX_BYTES)
    if provider == "github" and data.startswith(b"version https://git-lfs.github.com/spec/"):
        pointer = re.search(rb"(?m)^oid sha256:([a-f0-9]{64})\r?\nsize (\d+)\r?$", data)
        if not pointer or not 0 < int(pointer[2]) <= MAX_BYTES:
            raise ValueError("invalid Git LFS pointer or size")
        expected, size = pointer[1].decode("ascii"), int(pointer[2])
        url = f"https://media.githubusercontent.com/media/{repo}/{revision}/{quote(path)}"
        data = download(url, MAX_BYTES)
    if size is not None and len(data) != size:
        raise ValueError("upstream size mismatch")
    if expected and digest(data) != expected:
        raise ValueError("upstream digest mismatch")
    return revision, url, data, extra


def classify(source, revision, url, data):
    kind = source.get("kind", "weights")
    # ReDimNet2 ships as a Tape-exported ONNX. Never execute or deserialize the upstream .pt.
    pinned = source["source_sha256"] if kind == "checkpoint" else source["sha256"]
    checksum = pinned if data is None else digest(unpack(data, source))
    packed = source["source_sha256"] if data is None else digest(data)
    record = dict(id=source["id"], kind=kind, repo=source["repo"], path=source["path"],
                  file=source["file"], revision=revision, url=url, pinned_sha256=pinned,
                  sha256=checksum, source_sha256=packed)
    if checksum != pinned:
        return "candidates", record
    return ("unchanged" if packed == source["source_sha256"] else "repacked"), record


def scan(sources, fetcher=fetch):
    report = dict(schema=1, unchanged=[], repacked=[], candidates=[], errors=[])
    for source in sources:
        name = source["id"]
        try:
            revision, url, data, *metadata = fetcher(source)
            status, record = classify(source, revision, url, data)
            if metadata:
                record.update(metadata[0])
            if record.get("license_changed"):
                report["errors"].append({"id": name, "error": "license or notice changed; manual review required"})
            report[status].append(record)
        except (OSError, EOFError, ValueError, LookupError, TypeError, AttributeError,
                HTTPException, tarfile.TarError, zlib.error) as exc:
            # Do not log signed redirect URLs, response bodies, or request headers.
            reason = f"HTTP {exc.code}" if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__
            if type(exc) is ValueError:
                reason = str(exc)[:180]
            report["errors"].append({"id": name, "error": reason})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("sources.json"))
    parser.add_argument("--output", type=Path, default=Path("candidates.json"))
    parser.add_argument("--only", nargs="+", action="extend", help="limit to one or more source IDs")
    args = parser.parse_args()
    if args.output.resolve() == args.sources.resolve():
        parser.error("output must not overwrite sources")
    config = json.loads(args.sources.read_text(encoding="utf-8"))
    sources = config["sources"]
    names = {source["id"] for source in sources}
    if config["schema"] != 1 or len(names) != len(sources) or not names:
        parser.error("expected schema 1 and distinct source IDs")
    if args.only:
        if not set(args.only) <= names:
            parser.error("unknown source ID")
        sources = [source for source in sources if source["id"] in args.only]
    report = scan(sources)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(", ".join(f"{key}: {len(items)}" for key, items in report.items() if key != "schema"))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
