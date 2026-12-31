"""Compare the reversible and ordinary gradients on the very same full-size batch."""

from pathlib import Path
import itertools, argparse, json
import torch
from torch.nn import functional as F
from reproduce_s3 import Tracker, B, TRAIN, batch_group, digest, save


def load_fork(folder):
    state = torch.load(folder / "fork.pt", map_location="cpu", weights_only=True)
    meta = json.loads((folder / "prefix.json").read_text())
    assert digest(state["model"]) == meta["model_sha256"] and meta["reproduced"]
    assert all(i["step"].item() == state["step"] for i in state["optimizer"]["state"].values())
    m = Tracker(176, False, True).cuda()
    m.load_state_dict(state["model"])
    return state, m


def gradient(m, x, y, r, method):
    m.zero_grad(set_to_none=True)
    logits = m(x, r, method)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    g = torch.autograd.grad(loss, tuple(m.parameters()))
    return logits.detach(), loss.item(), torch.cat([v.flatten() for v in g]).double()


def pair(m, x, y, r):
    a, la, ga = gradient(m, x, y, r, "full")
    b, lb, gb = gradient(m, x, y, r, "reference")
    row = dict(
        loops=r,
        examples=len(x),
        length=x.size(1),
        rev_loss=la,
        reference_loss=lb,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        max_abs_logit_error=(a - b).abs().max().item(),
        reference_gradient_norm=gb.norm().item(),
        relative_gradient_error=((ga - gb).norm() / gb.norm().clamp_min(1e-20)).item(),
        cosine=F.cosine_similarity(ga, gb, dim=0).item(),
    )
    return row, gb


def audit(folder):
    state, m = load_fork(folder)
    (x, y), ds = batch_group(state["seed"], state["step"] // 100)
    gs, rows = {}, []
    for r in TRAIN:
        torch.cuda.reset_peak_memory_stats()
        row, gs[r] = pair(m, x[:B], y[:B], r)
        rows.append(row)
        print(row, flush=True)
        save(dict(pairs=rows, first_training_depths=ds[:8]), folder / "fork_gradients.json")
    angles = {
        f"{a}-{b}": F.cosine_similarity(gs[a], gs[b], dim=0).item()
        for a, b in itertools.combinations(TRAIN, 2)
    }
    print(angles, flush=True)
    save(
        dict(pairs=rows, first_training_depths=ds[:8], between_depth_cosines=angles),
        folder / "fork_gradients.json",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("data"))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        audit(p.parse_args().folder)
