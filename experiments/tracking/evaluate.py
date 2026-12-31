"""Test all frozen states on one common bank after every training arm has finished."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from reproduce_s3 import TEST, Tracker, accuracy, check, save, streams
from verify import ARMS, N, SEEDS, SCHEDULES, TEST_SEED, audit, verified_weights


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scores(folder, seed, d):
    rec = json.loads((folder / f"test_{seed}.json").read_text())
    path = folder / f"correct_{seed}.npz"
    assert rec["seed"] == seed and rec["test_seed"] == TEST_SEED and rec["n"] == N
    assert rec["weights"] == {a: d["arms"][a]["state_sha256"] for a in ARMS}
    assert rec["correctness_sha256"] == sha(path)
    assert rec["taps"] == list(TEST)
    scores = {}
    with np.load(path, allow_pickle=False) as arr:
        assert set(arr.files) == set(ARMS)
        for a in ARMS:
            raw = np.unpackbits(arr[a], axis=-1)
            assert raw.shape == (len(TEST), N, 128)
            scores[a] = raw
    return scores, rec


def run(root, resume):
    records = audit(root)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for frozen evaluation")
    # This is the first use of a test sequence. The training process never generates it.
    test = streams(N, 128, TEST_SEED)
    test_hash = hashlib.sha256(b"".join(t.numpy().tobytes() for t in test)).hexdigest()
    data = tuple(t.cuda() for t in test)
    m = Tracker(176, False, True).cuda()
    for seed in SEEDS:
        for sc in SCHEDULES:
            d = records[sc, seed]
            source = root / sc
            folder = root / "scores" / sc
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / f"test_{seed}.json"
            if path.exists():
                if not resume:
                    raise FileExistsError("Use --resume to reuse verified existing scores.")
                _, old = load_scores(folder, seed, d)
                assert old["test_sha256"] == test_hash
                print("Already evaluated", sc, seed, flush=True)
                continue
            info = dict(
                seed=seed,
                schedule=sc,
                test_seed=TEST_SEED,
                n=N,
                taps=TEST,
                test_sha256=test_hash,
                weights={},
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
            )
            packed = {}
            for arm in ARMS:
                m.load_state_dict(verified_weights(source, seed, arm, d))
                info["weights"][arm] = d["arms"][arm]["state_sha256"]
                hits = accuracy(m, data, 128, TEST).numpy()
                packed[arm] = np.packbits(hits, axis=-1)
                for loops, row in zip(TEST, hits.mean(1)):
                    h = int(np.cumprod(row >= 0.9).sum())
                    print(
                        sc,
                        seed,
                        arm,
                        "R",
                        loops,
                        "H90",
                        h,
                        "P32/64/128",
                        np.round(100 * row[[31, 63, 127]], 2).tolist(),
                        flush=True,
                    )
                if arm == "full":
                    info["parity"] = [
                        check(m, data[0][:4, :32], data[1][:4, :32], r) for r in (8, 64, 128)
                    ]
            file = folder / f"correct_{seed}.npz"
            temp = file.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f, **packed)
            temp.replace(file)
            info["correctness_sha256"] = sha(file)
            save(info, path)
            load_scores(folder, seed, d)
            print("Saved", sc, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--resume", action="store_true")
    cfg = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cfg.root, cfg.resume)
