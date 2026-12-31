"""Enumerate all 36 S3 pairs and check the start-token ambiguity on saved states."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import torch
from reproduce_s3 import TABLE, TEST, Tracker, digest, streams


@torch.no_grad()
def audit(folder):
    paths = sorted(folder.glob("weights_*.pt"))
    if not paths:
        raise ValueError("No local states. Train with --weights to run the pair audit.")
    x = torch.tensor(list(itertools.product(range(6), repeat=2)))
    diag = x[:, 0] == x[:, 1]
    gold = TABLE[x[:, 0], x[:, 1]]
    ambiguous = diag & (x[:, 0] != gold)
    assert int(ambiguous.sum()) == 5
    rows = []
    for path in paths:
        _, seed, method = path.stem.split("_", 2)
        cfg = json.loads((folder / f"metrics_{seed}.json").read_text())
        bos = cfg["config"].get("bos", False)
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert digest(state) == cfg["arms"][method]["state_sha256"]
        ns = cfg["config"]["examples"]
        bank, _ = streams(ns, 128, cfg["test_seed"])
        blocked = (bank[:, 0] == bank[:, 1]) & (bank[:, 0] != 0)
        model = Tracker(176, False, bos).eval()
        model.load_state_dict(state)
        scores = model.roll(model.inputs(x), max(TEST), taps=TEST)
        for r, l in scores.items():
            preds = l.argmax(-1)
            rows.append(
                {
                    "seed": seed,
                    "arm": method,
                    "bos": bos,
                    "loops": r,
                    "pairs_correct_at_1_of_36": int((preds[:, 0] == x[:, 0]).sum()),
                    "pairs_correct_at_2_of_36": int((preds[:, 1] == gold).sum()),
                    "identical_answers_on_doubles_of_6": int((preds[diag, 1] == preds[diag, 0]).sum()),
                    "max_logit_gap_on_doubles": float((l[diag, 1] - l[diag, 0]).abs().max()),
                    "nonidentity_doubles_in_test": int(blocked.sum()),
                    "test_size": ns,
                }
            )
    with (folder / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(
        f"Verified {len(paths)} states, evaluated all 36 pairs at {len(TEST)} depths, wrote pairs.csv."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    torch.set_num_threads(2)
    audit(p.parse_args().folder)
