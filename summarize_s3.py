"""Verify scaled S3 run records and summarize paired training conditions."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ARMS = ("full", "trunc_step", "trunc_time")
DEPTHS = (8, 16, 32, 64, 128)
TARGETS = (1, 2, 4, 8, 16, 32, 64, 128)


def read(folder, seeds):
    answers = {}
    reports = {}
    for seed in seeds:
        d = json.loads((folder / f"metrics_{seed}.json").read_text())
        bos = d["config"].get("bos", False)
        assert d["seed"] == seed and d["parameters"] == 425216 + 176 * int(bos)
        assert d["test_seed"] == (8888402 if bos else 8888401)
        assert d["train_depths"] == list(DEPTHS[:-1]) and d["test_seed"] != d["validation_seed"]
        assert set(d["arms"]) == set(ARMS)
        f, s, t = [d["arms"][k] for k in ARMS]
        assert f["updates"] == s["updates"] == d["config"]["steps"]
        assert f["depth_counts"] == s["depth_counts"]
        for a in d["arms"].values():
            assert set(a["depth_counts"]) == set(map(str, DEPTHS[:-1]))
            assert max(a["depth_counts"].values()) == min(a["depth_counts"].values())
            assert sum(a["depth_counts"].values()) == a["updates"]
        assert t["updates"] >= s["updates"]
        assert t["train_seconds"] >= f["train_seconds"]
        assert t["train_seconds"] - f["train_seconds"] < max(1.0, 0.005 * f["train_seconds"])
        for history in (d["full_log"], d["trunc_log"]):
            assert history[0]["length"] == 4
            for prev, cur in zip(history, history[1:]):
                if prev["length"] != cur["length"]:
                    assert prev["validation_at_64"] >= 0.90 and cur["length"] == 2 * prev["length"]
        for checks in (d["full_graph_check"], d["trunc_graph_check"]):
            assert all(r in DEPTHS[:-1] and err <= 1e-5 for _, r, err in checks)
        reports[seed] = d
        with (folder / f"accuracy_{seed}.csv").open() as fp:
            for row in csv.DictReader(fp):
                key = (seed, row["arm"], int(row["loops"]))
                assert key not in answers
                acc = [float(row[f"h{h}"]) for h in range(1, 129)]
                assert all(0 <= v <= 100 for v in acc)
                horizon = next((i for i, v in enumerate(acc) if v < 90.0), 128)
                assert int(row["horizon90"]) == horizon
                answers[key] = [horizon] + acc
    assert len(answers) == len(seeds) * len(ARMS) * len(DEPTHS)
    assert len({reports[s]["test_seed"] for s in seeds}) == 1
    assert len({reports[s]["init_sha256"] for s in seeds}) == len(seeds)
    return answers, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 777, 2026])
    args = parser.parse_args()
    seeds = args.seeds
    ans, reports = read(args.folder, seeds)
    with (args.folder / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "inference_loops",
                *[f"horizon90_seed_{s}" for s in seeds],
                *[f"accuracy_pct_at_{h}" for h in TARGETS],
            ]
        )
        for arm in ARMS:
            for r in DEPTHS:
                rows = [ans[s, arm, r] for s in seeds]
                w.writerow(
                    [
                        arm,
                        r,
                        *[row[0] for row in rows],
                        *[round(mean(row[h] for row in rows), 4) for h in TARGETS],
                    ]
                )
    with (args.folder / "positions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "seed",
                "loops",
                "h90",
                "farthest_single_position_at_90",
                *[f"pct_{h}" for h in TARGETS],
            ]
        )
        for (seed, arm, loops), row in ans.items():
            farthest = max((h for h in range(1, 129) if row[h] >= 90), default=0)
            w.writerow([arm, seed, loops, row[0], farthest, *[row[h] for h in TARGETS]])
    with (args.folder / "budget.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "seed",
                "updates",
                "tokens",
                "train_seconds",
                "peak_allocated_MiB",
                "final_train_length",
                "h90_r64",
                "h90_r128",
                "change_at_16_pp",
                "change_at_32_pp",
            ]
        )
        for arm in ARMS:
            for s in seeds:
                d = reports[s]["arms"][arm]
                before, after = ans[s, arm, 64], ans[s, arm, 128]
                w.writerow(
                    [
                        arm,
                        s,
                        d["updates"],
                        d["tokens"],
                        round(d["train_seconds"], 3),
                        round(d["peak_allocated_MiB"], 2),
                        d["train_length"],
                        before[0],
                        after[0],
                        round(after[16] - before[16], 4),
                        round(after[32] - before[32], 4),
                    ]
                )
    print(
        "Checked schedules, validation gates, replay errors, timing and accuracy horizons for seeds",
        seeds,
    )


if __name__ == "__main__":
    main()
