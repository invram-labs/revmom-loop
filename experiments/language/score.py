"""After training freezes, evaluate one sequence of 128 iterations with five readouts."""

import argparse
import hashlib
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from pilot import (
    B,
    T,
    STEPS,
    TRAIN,
    TEST,
    SNAPS,
    ORDER,
    get_ids,
    inspect_hardware,
    load_frozen,
    log,
    make,
    make_batch,
    probe,
    read,
    run_steps,
    save,
    sequence,
    state_hash,
    store,
    tensor_hash,
)


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_budgets(meta):
    assert set(meta["runs"]) == set(ORDER)
    assert set(meta["frozen"]) == set(SNAPS)
    assert meta["steps"] == STEPS and meta["training_depths"] == list(TRAIN)
    for key, rec in meta["frozen"].items():
        name = "trunc8" if key.startswith("trunc8") else key
        rows = meta["runs"][name]["history"]
        at = [e for e in rows if e["updates"] == rec["updates"]]
        assert len(at) == 1 and at[0]["seconds"] == rec["seconds"]
        t, n = 0, 0
        for row in rows:
            assert 0 < row["updates"] - n <= 100 and row["updates"] % 4 == 0
            assert row["seconds"] > t and math.isfinite(row["mean_ce"])
            n, t = row["updates"], row["seconds"]
        if name != "trunc8":
            assert n == STEPS


@torch.no_grad()
def evaluate(m, seq):
    m.eval()
    result = []
    for begin in range(0, len(seq), B):
        batch = seq[begin : begin + B]
        x, y = batch[:, :-1], batch[:, 1:]
        hidden = run_steps(m, x, max(TEST), "tapped", taps=TEST)
        if begin == 0:
            discrepancies = {r: (hidden[r] - m.forward_hidden(x, r)).abs().max().item() for r in TEST}
            assert max(discrepancies.values()) < 1e-5
        nll = []
        for r in TEST:
            logits = m.head(hidden[r].reshape(-1, m.d))
            nll.append(F.cross_entropy(logits, y.reshape(-1), reduction="none").view(-1, T))
            del logits
        result.append(torch.stack(nll, 0).cpu())
    z = torch.cat(result, dim=1)
    assert torch.isfinite(z).all() and z.min() >= 0
    return z, discrepancies


def main(cfg):
    hw = inspect_hardware(cfg.device)
    info = read(cfg.out / "training.json")
    assert cfg.out.is_dir()
    cfg.seed = info["seed"]
    assert hw["device"] == info["hardware"]["device"]
    assert digest_file(Path(__file__).parent / "pilot.py") == info["script_sha256"]
    assert info["data"] == read(cfg.data / "data.json")
    check_budgets(info)
    model = make(cfg.seed)
    assert state_hash(model.state_dict()) == info["initial_sha256"]
    for label in SNAPS:
        model.load_state_dict(load_frozen(cfg, info, label))
    model.cuda()
    train = get_ids(cfg.data, "train")
    ds, offs = sequence(cfg.seed, train, STEPS)
    assert tensor_hash(offs) == info["first_5000_batch_sha256"]
    assert hashlib.sha256(bytes(ds)).hexdigest() == info["first_5000_depth_sha256"]
    for_probe = make_batch(train, offs[:1])[0].cuda()
    log("All training snapshots verified for", cfg.seed)
    hold = get_ids(cfg.data, "heldout")
    assert hold.numel() == 1 + info["data"]["validation_targets"] == 131073
    seq = hold.unfold(0, T + 1, T).contiguous().cuda()
    assert torch.equal(seq[:, 1:].reshape(-1).cpu(), hold[1:])
    report = dict(
        seed=cfg.seed,
        hwspec=hw,
        depths=TEST,
        context=T,
        targets=int(hold.numel() - 1),
        data_sha256=tensor_hash(hold),
        methods={},
        score_sha256=digest_file(Path(__file__)),
    )
    for label in SNAPS:
        model.load_state_dict(load_frozen(cfg, info, label))
        model.train()
        probes = [probe(model, for_probe, r) for r in (8, 64, 128)]
        log(label, "gradient checks", [(p["loops"], round(p["relative_l2"], 9)) for p in probes])
        t0 = time.perf_counter()
        nll, errs = evaluate(model, seq)
        assert nll.shape == (len(TEST), 1024, T)
        per_depth = [v.double().mean().item() for v in nll]
        stats = [dict(loops=r, nll_nats=v, ppl=math.exp(v)) for r, v in zip(TEST, per_depth)]
        f = cfg.out / (label + "_nll.pt")
        store(f, nll)
        report["methods"][label] = dict(
            metrics=stats,
            scoring_seconds=time.perf_counter() - t0,
            probes=probes,
            tap_max_errors=errs,
            nll_sha256=tensor_hash(nll),
            model_sha256=info["frozen"][label]["state_sha256"],
        )
        save(cfg.out / "scores.json", report)
        log("PPL", label, [round(r["ppl"], 3) for r in stats])
    log("EVALUATION_COMPLETE", cfg.seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="")
    p.add_argument("--data", type=Path, default=Path("prepared"))
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
