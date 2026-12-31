"""Audit logged curriculum, clocks, state hashes and paired starting weights."""

import argparse
import json
import math
from pathlib import Path
import torch
from reproduce_s3 import B, LENGTHS, TRAIN, Tracker, digest, snapshot, streams

SEEDS = (42, 777, 2026)
SCHEDULES = ("baseline", "rerun")
ARMS = ("full", "trunc_step", "trunc_time")
TEST_SEED = 8888403
N = 4096


def checked_log(schedule, report, arm):
    stats = report["arms"][arm]
    end = stats["updates"]
    if arm == "trunc_time":
        assert end >= 5000 and stats["train_seconds"] >= report["arms"]["full"]["train_seconds"]
    else:
        assert end == 5000
    assert end % 4 == 0
    assert stats["depth_counts"] == {str(r): end // 4 for r in TRAIN}
    key = "full_log" if arm == "full" else "trunc_log"
    rows = [row for row in report[key] if row["update"] <= end]
    level = 0
    prior = count = 0
    secs = 0.0
    for row in rows:
        u = row["update"]
        length = row["length"]
        assert length == LENGTHS[level] and u == min(prior + 100, end)
        assert row["seconds"] > secs
        assert math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"])
        secs = row["seconds"]
        count += B * length * (u - prior)
        prior = u
        rate = (0.00015 if length == 64 and schedule == "rerun" else 0.0015) * min(u / 200, 1.0)
        if schedule == "rerun" or "lr" in row:
            assert math.isclose(row["lr"], rate, abs_tol=1e-15)
        val = row["validation_at_64"]
        assert (val is not None) == (u % 200 == 0)
        if val is not None:
            assert 0 <= val <= 1 and (val * 1024).is_integer()
            if length >= 32 and schedule == "rerun":
                assert 0 <= row["validation_pos32"] <= 1
                if length == 32:
                    assert val == row["validation_pos32"]
            if val >= 0.90 and level < len(LENGTHS) - 1:
                level += 1
    assert rows[-1]["length"] == stats["train_length"]
    assert prior == end and secs == stats["train_seconds"] and count == stats["tokens"]
    if schedule == "rerun":
        assert stats["final_lr"] == rate
    return rows


def read_record(folder, schedule, seed):
    report = json.loads((folder / f"metrics_{seed}.json").read_text())
    assert report["seed"] == seed and report["parameters"] == 425392
    assert report["validation_seed"] == 774401 and report["training_dtype"] == "FP32"
    assert list(TRAIN) == report["train_depths"] and set(ARMS) == set(report["arms"])
    cfg = report["config"]
    assert cfg["steps"] == 5000 and cfg["bos"] and cfg["examples"] == N
    assert not cfg["eager"]
    if schedule == "rerun":
        assert report["test_seed"] == TEST_SEED and cfg["promoted_lr"] == 0.00015
    elif "promoted_lr" in cfg:
        assert cfg["promoted_lr"] == 0.0015
    else:
        assert report["previous_test_seed"] == 8888402
    for arm in ARMS:
        checked_log(schedule, report, arm)
    for mode in ["full", "trunc"]:
        checks = report[f"{mode}_graph_check"]
        used = {(r["length"], d) for r in report[f"{mode}_log"] for d in TRAIN}
        assert used == {(length, d) for length, d, _ in checks}
        assert all(0 <= err < 1e-4 for _, _, err in checks)
    return report


def verified_weights(folder, seed, arm, report):
    path = folder / f"weights_{seed}_{arm}.pt"
    w = torch.load(path, map_location="cpu", weights_only=True)
    assert digest(w) == report["arms"][arm]["state_sha256"], str(path)
    return w


def inspect_pair(old, new):
    """Count identical logged training blocks before the policy can differ."""
    paired = {}
    for mode in ("full", "trunc"):
        a, b = old[mode + "_log"], new[mode + "_log"]
        count = 0
        for x, y in zip(a, b):
            if 64 in (x["length"], y["length"]):
                break
            if any(x[k] != y[k] for k in ("update", "length", "loss", "grad_norm", "validation_at_64")):
                break
            count = x["update"]
        paired[mode] = count
    return paired


def audit(root, schedules=SCHEDULES, cpu_check=False):
    if not __debug__:
        raise RuntimeError("Run Python without -O so verification is enabled")
    cpu_data = streams(6, 32, 999910)[0]
    records = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Tracker(176, False, True).eval()
        init = digest(snapshot(model))
        for sc in schedules:
            folder = root / sc
            d = read_record(folder, sc, seed)
            assert d["init_sha256"] == init
            records[sc, seed] = d
            for arm in ARMS:
                weights = verified_weights(folder, seed, arm, d)
                model.load_state_dict(weights, strict=True)
                if cpu_check:
                    with torch.no_grad():
                        ref = model(cpu_data, 64, "reference")
                        tap = model.roll(model.inputs(cpu_data), 64, taps=(8, 64))[64]
                        early = model(cpu_data[:, :16], 64, "reference")
                        assert (ref - tap).abs().max() < 1e-4
                        assert torch.equal(early.argmax(-1), ref[:, :16].argmax(-1))
            print(sc, seed, "verified three frozen models", flush=True)
        if len(schedules) == 2:
            print(
                "Identical logged updates up to",
                inspect_pair(records["baseline", seed], records["rerun", seed]),
                flush=True,
            )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--only", choices=SCHEDULES)
    parser.add_argument("--cpu-check", action="store_true")
    cfg = parser.parse_args()
    torch.set_num_threads(2)
    audit(cfg.root, [cfg.only] if cfg.only else SCHEDULES, cfg.cpu_check)
