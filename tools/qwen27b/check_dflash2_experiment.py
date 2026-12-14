#!/usr/bin/env python3
"""Recompute the gfx1151 DFlash2 experiment from per-request measurements."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

DATA = (Path(__file__).resolve().parents[2] / "docs/internal/models"
        / "qwen3.8-27b/artifacts/gfx1151-dflash2")


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(rows):
    def total(key):
        return sum(float(row[key]) for row in rows)

    n = len(rows)
    duration = max(float(r["end_s"]) for r in rows) - min(float(r["start_s"]) for r in rows)
    tpots = [(1000 * float(r["e2e_s"]) - float(r["ttft_ms"])) / (int(r["output"]) - 1)
             for r in rows]
    return dict(n=n, input=total("input"), output=total("output"), wall_s=duration,
                pp_tok_s=1000 * total("input") / total("pp_ms"),
                ttft_ms=total("ttft_ms") / n, tpot_ms=fmean(tpots),
                decode=fmean(1000 / t for t in tpots),
                server_decode=fmean(float(r["output"]) / float(r["server_decode_s"])
                                    for r in rows),
                output_tok_s=total("output") / duration, e2e_s=total("e2e_s") / n,
                per_round=total("output") / total("rounds"),
                draft_pct=100 * total("accepted") / total("draft"),
                visible=total("body"), cache=total("cache"))


def main():
    requests = defaultdict(list)
    for row in read("requests.csv"):
        requests[row["run"], row["c"]].append(row)
    results = defaultdict(list)
    fingerprints = set()
    runs = read("runs.csv")
    require(len(requests) == len(runs) == 16, "incomplete experiment")
    for run in runs:
        key = run["run"], run["c"]
        rows = requests.pop(key)
        group = run["run"].split("-")[0]
        require([int(r["seq"]) for r in rows] == list(range(1, 41)), key)
        require(run["errors"] == run["cache"] == "0", key)
        if group != "unseeded":
            fingerprints.add(run["requests_sha256"])
        actual = summarize(rows)
        for name, value in actual.items():
            require(math.isclose(value, float(run[name]), rel_tol=1e-8, abs_tol=1e-8),
                    (key, name, value, run[name]))
        if group == "prototype":
            actual["matched"] = {r["seq"] for r in rows if r["same_completion"] == "1"}
        results[group, run["c"]].append(actual)
    require(len(fingerprints) == 1, "seeded requests differ")
    metrics = "pp_tok_s ttft_ms tpot_ms decode server_decode output_tok_s e2e_s per_round".split()
    print("variant C runs", *metrics)
    for c in ("4", "8"):
        for group, expected in (("upstream", 1), ("prototype", 2), ("unseeded", 5)):
            series = results[group, c]
            require(len(series) == expected, (group, c))
            if group == "prototype":
                require(series[0]["matched"] == series[1]["matched"] and
                        len(series[0]["matched"]) == 7, "completion matches")
            print(group, c, len(series), *(f"{median(r[m] for r in series):.2f}" for m in metrics))

    checks = defaultdict(list)
    for row in read("logits.csv"):
        checks[row["check"]].append(row)
    expected = {"strict-batch": (626, 626, 626), "accelerated-vs-strict": (626, 624, 4),
                "accelerated-vs-matched": (626, 626, 8), "wide-batch": (256, 256, 256)}
    require(checks.keys() == expected.keys(), "missing checks")
    print("check rows top_equal byte_equal")
    for name, rows in checks.items():
        score = (len(rows), sum(int(r["top_equal"]) for r in rows),
                 sum(int(r["byte_equal"]) for r in rows))
        require(score == expected[name], (name, score))
        print(name, *score)
        for r in rows:
            if r["top_equal"] == "0":
                print("  changed argmax", *(k + "=" + r[k] for k in ("case", "row", "context", "width")))

    replay = defaultdict(list)
    for row in read("single-history.csv"):
        replay[row["check"]].append(row)
    expected = {"batched-strict": (83, 83), "accelerated": (81, 0),
                "accelerated-matched": (83, 1), "threshold1024": (83, 1),
                "no-padding": (81, 0), "min64": (81, 0)}
    require(replay.keys() == expected.keys(), "missing single-history comparisons")
    print("single history, 83 rows per check")
    for name, rows in replay.items():
        flips = [(r["context"], r["width"], r["ref_top"], r["top"])
                 for r in rows if r["ref_top"] != r["top"]]
        score = (len(rows) - len(flips), sum(int(r["byte_equal"]) for r in rows))
        require(len(rows) == 83 and score == expected[name], (name, score))
        if flips:
            require(flips == [("1029", w, "16236", "50056") for w in ("48", "32")], flips)
        print(name, len(rows), *score)


if __name__ == "__main__":
    main()
