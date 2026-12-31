"""Local small-model study of activation schedules at low iteration counts.
Run with a CUDA GPU using python short_depth.py short.json.
"""

import gc
import json
import math
import argparse
import torch
from pathlib import Path
from benchmark_checkpointing import bench

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.parent.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(2)
shape = (8, 256, 384, 6, 256, 24)
dev = torch.device("cuda")
out = dict(
    device=torch.cuda.get_device_name(),
    torch=torch.__version__,
    shape=dict(zip(("B", "T", "D", "H", "V", "K"), shape)),
    seed=2026,
    precision="BF16 blocks, FP32 states",
    repeats=7,
    rows=[],
)
for depth in (1, 2, 4, 8, 16, 32):
    ref = None
    for mode in ("plain", "step", "segment", "reverse"):
        gc.collect()
        torch.cuda.empty_cache()
        row = bench("momentum", mode, depth, shape, 2026, dev, 7)
        if ref is None:
            ref = row["warmup_loss"]
        assert math.isfinite(ref) and abs(row["warmup_loss"] - ref) < 1e-5
        out["rows"].append(row)
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(depth, mode, round(row["peak_MiB"], 2), round(row["median_ms"], 3), flush=True)
