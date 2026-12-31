#!/usr/bin/env python3
"""Build a reviewable registry diff. The monitor never updates the approved pins."""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import subprocess


def proposal(registry, report):
    proposed = copy.deepcopy(registry)
    for item in report["candidates"]:
        if item["id"] != "tinyasr-ru-it":
            continue
        row, = [s for s in proposed["sources"] if s["id"] == item["id"]]
        if (item.get("license_changed") is not False or item.get("license_sha256") != row["license_sha256"]
                or any(error["id"] == item["id"] for error in report["errors"])):
            return None
        if any(row[key] != item[key] for key in ("repo", "path", "file")) or item["pinned_sha256"] != row["sha256"]:
            raise ValueError("unexpected upstream or baseline")
        for key, length in (("revision", 40), ("source_sha256", 64), ("sha256", 64)):
            if not re.fullmatch("[0-9a-f]{%d}" % length, item[key]):
                raise ValueError("source IDs must be full hexadecimal digests")
            row[key] = item[key]
        return proposed
    return None


def summary(report):
    lines = ["## Model scan", "", "| Model | Result | SHA-256 (prefix) |", "|---|---|---|"]
    for key in ("candidates", "unchanged", "repacked", "errors"):
        for row in report[key]:
            lines.append(f"| {row['id']} | {row.get('error', key)} | {row.get('sha256','')[:12]} |")
    return "\n".join(lines) + "\n"


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True)


def notify(report):
    # No credentials are passed to model download, decoding or PR code in this job.
    titles = set(gh("api", "--paginate", "repos/{owner}/{repo}/issues?state=all&per_page=100",
                    "--jq", ".[].title").splitlines())
    run = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    for item in report["candidates"]:
        name, sha = item["id"], item["sha256"]
        if not re.fullmatch("[a-z0-9-]+", name) or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("invalid candidate")
        title = f"Model update · {name} · {sha[:12]}"
        if title in titles:
            continue
        status = "Requires model-specific evaluation and manual review."
        if item.get("license_changed"):
            status = "License or notice changed. Hold for review."
        elif name == "tinyasr-ru-it":
            status = "Adapter checks (macOS and Windows): " + os.environ.get("CHECKS", "pending")
        elif item["kind"] == "checkpoint":
            status = "Raw checkpoint only. Review and re-export the ONNX model before testing."
        body = (f"**{name}**\n\nCurrent SHA-256: `{item['pinned_sha256']}`\n\n"
                f"Candidate SHA-256: `{sha}`\n\n{status}\n\n[Scan and artifacts]({run})\n\n"
                "Check the license, runtime compatibility, quality and regressions before promotion. "
                "No installed model has changed.")
        print(gh("issue", "create", "--title", title, "--body", body).strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notify", action="store_true")
    parser.add_argument("--dir", type=Path, default=Path("scan"))
    args = parser.parse_args()
    report = json.loads((args.dir / "candidates.json").read_text())
    if args.notify:
        notify(report)
    else:
        candidate = proposal(json.loads(Path("sources.json").read_text()), report)
        if candidate:
            (args.dir / "proposal.json").write_text(json.dumps(candidate, indent=2) + "\n")
        print(summary(report))
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a") as out:
                print("tiny=" + str(bool(candidate)).lower(), file=out)
                print("changes=" + str(bool(report["candidates"])).lower(), file=out)
