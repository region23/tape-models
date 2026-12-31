#!/usr/bin/env python3
"""Compare the two runtimes in CSV produced by Tape/scripts/mixed-speech.py."""
import argparse, csv, json, re
from collections import Counter
from pathlib import Path


def tokens(s):
    return re.findall(r"[^\W_]+", s.casefold().replace("ё", "е"))


def errors(ref, hyp):
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref):
        current = [i + 1]
        for j, b in enumerate(hyp):
            current.append(min(current[j] + 1, previous[j + 1] + 1, previous[j] + (a != b)))
        previous = current
    return previous[-1]


def score(rows, mode):
    total = sum(len(tokens(row["reference"])) for row in rows)
    miss = sum(errors(tokens(row["reference"]), tokens(row[mode])) for row in rows)
    return {
        "cases": len(rows),
        "exact": sum(int(row["exact_" + mode]) for row in rows),
        "words": total,
        "edit_errors": miss,
        "wer_percent": round(miss * 100 / total, 2),
        "terms_present": sum(int(row["hits_" + mode]) for row in rows),
        "terms_total": sum(len(list(filter(None, row["terms"].split("|")))) for row in rows),
    }


def analyze(path, extra=False):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = 20 if extra else 27
    if Counter(row["runtime"] for row in rows) != {"Tape": expected, "test-1": expected}:
        raise ValueError(f"Expected {expected} baseline and {expected} candidate records")
    groups = {}
    cases = {}
    for key, name in (("Tape", "baseline"), ("test-1", "candidate")):
        subset = [row for row in rows if row["runtime"] == key]
        mixed = [row for row in subset if row["case"] != "0"]
        controls = [row for row in subset if row["case"] == "0"]
        if len(controls) != (0 if extra else 3) or len({(r["case"], r["style"]) for r in subset}) != expected:
            raise ValueError("Incomplete or duplicated records")
        cases[name] = subset
        if extra:
            groups[name] = {mode: score(mixed, mode) for mode in ("ru", "auto")}
            continue
        groups[name] = {
            "mixed_auto": score(mixed, "auto"),
            "mixed_ru": score(mixed, "ru"),
            "controls_auto": score(controls, "auto"),
            "all_auto": score(subset, "auto"),
            "mixed_ru_auto_text_equal": sum(r["auto"] == r["ru"] for r in mixed),
            "styles_auto": {st: score([r for r in mixed if r["style"] == st], "auto")
                           for st in ("latin", "phonetic", "joined", "paused")},
        }
    diffs = []
    for a, b in zip(cases["baseline"], cases["candidate"]):
        if any(a[k] != b[k] for k in ("case", "style", "reference", "terms", "plan")):
            raise ValueError("Mismatched paired inputs or language plans")
        if a["auto"] == b["auto"]:
            continue
        r = tokens(a["reference"])
        diffs.append({"case": a["case"], "style": a["style"], "reference": a["reference"],
                      "baseline": a["auto"], "candidate": b["auto"],
                      "delta_edits": errors(r, tokens(b["auto"])) - errors(r, tokens(a["auto"])),
                      "delta_terms": int(b["hits_auto"]) - int(a["hits_auto"])})
    groups["changes_auto"] = diffs
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("extra", type=Path)
    args = p.parse_args()
    print(json.dumps({"standard": analyze(args.csv), "additional": analyze(args.extra, extra=True)},
                     ensure_ascii=False, indent=2))
