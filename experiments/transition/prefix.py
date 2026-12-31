"""Replay the exact start-marker training history to the first promotion from 32 to 64."""

import argparse
import json
import time
from pathlib import Path
import torch
from reproduce_s3 import Tracker, Engine, B, digest, snapshot, streams, batch_group, accuracy, save


def optimizer(m):
    return torch.optim.AdamW(m.parameters(), lr=0.0015, weight_decay=0.01, fused=True)


def replay(history, out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    logged = json.loads(history.read_text())
    seed = logged["seed"]
    assert logged["parameters"] == 425392 and logged["config"]["bos"]
    out.mkdir(parents=True, exist_ok=True)
    dev = tuple(t.cuda() for t in streams(1024, 64, logged["validation_seed"]))
    torch.manual_seed(seed)
    init = snapshot(Tracker(176, False, True))
    assert digest(init) == logged["init_sha256"]
    m = Tracker(176, False, True).cuda()
    m.load_state_dict(init)
    opt = optimizer(m)
    eng = Engine(m, "full", True)
    n, level = 0, 4
    rows = []
    start = time.perf_counter()
    print("Replaying", seed, torch.cuda.get_device_name(), torch.__version__, flush=True)
    for block, target in enumerate(logged["full_log"]):
        assert target["length"] == level
        (x, y), depths = batch_group(seed, block)
        eng.prepare(level, x, y)
        for j in range(100):
            i = slice(j * B, (j + 1) * B)
            n += 1
            loss, norm = eng.update(x[i, :level], y[i, :level], depths[j], opt, n)
        score = None
        if n % 200 == 0:
            score = accuracy(m, dev, level, (64,))[0, :, -1].float().mean().item()
        row = dict(
            update=n, length=level, loss=loss.item(), grad_norm=norm.item(), validation_at_64=score
        )
        row["matches_archived_log"] = all(row[k] == target[k] for k in list(row))
        rows.append(row)
        print(
            n,
            level,
            score,
            row["matches_archived_log"],
            round(time.perf_counter() - start, 1),
            flush=True,
        )
        if score is not None and score >= 0.9:
            if level == 32:
                break
            level *= 2
    assert level == 32 and score is not None and score >= 0.9
    state = snapshot(m)
    end = dict(
        seed=seed,
        step=n,
        model_sha256=digest(state),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        history=rows,
        validation_seed=logged["validation_seed"],
        reproduced=all(r["matches_archived_log"] for r in rows),
        next_rows=logged["full_log"][n // 100 : n // 100 + 4],
        replay_seconds=time.perf_counter() - start,
    )
    save(end, out / "prefix.json")
    torch.save(dict(model=state, optimizer=opt.state_dict(), seed=seed, step=n), out / "fork.pt")
    print("Fork saved", end["step"], end["reproduced"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, default=Path("data/history_42.json"))
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(args.history, args.out)
