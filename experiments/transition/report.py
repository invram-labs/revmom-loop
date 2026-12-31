"""Verify the controls and calculate trajectory and endpoint summaries from saved measurements."""

import argparse, csv, json, statistics
from collections import Counter
from pathlib import Path
from branch import ARMS


def summary(root):
    def load(n):
        return json.loads((root / (n + ".json")).read_text())

    pre = load("prefix")
    assert pre["reproduced"] and pre["step"] == 1400
    rows = {m: load(m) for m in ARMS}
    assert len({a["batch_sha256"] for a in rows.values()}) == 1
    assert len({json.dumps(a["evaluation"][0], sort_keys=True) for a in rows.values()}) == 1
    out, raw = [], []
    for name in ["rev_graph", "rev", "autograd", "rev_graph_low", "rev_low", "autograd_low"]:
        d = rows[name]
        assert d["complete"] and len(d["history"]) == 200 and d["start_sha256"] == pre["model_sha256"]
        assert (d["method"], d["lr"]) == ARMS[name]
        assert Counter(h["depth"] for h in d["history"]) == {8: 50, 16: 50, 32: 50, 64: 50}
        ev = d["evaluation"]
        assert [v["step"] for v in ev] == list(range(0, 201, 20))
        assert len(d.get("graph_probes", [])) == (0 if d["eager"] else 18)
        for v in ev:
            z = v["at64"]["64"]
            raw.append(
                dict(
                    arm=name,
                    lr=d["lr"],
                    update=d["base"] + v["step"],
                    position32=z["32"],
                    position64=z["64"],
                    mean_first32=z["first32_avg"],
                    H90=z["h90"],
                )
            )
        end = ev[-1]
        a, b = end["at64"]["64"], end["fresh"]["64"]
        times = [v["at64"]["64"] for v in ev[1:]]
        norms = [h["preclip_norm"] for h in d["history"]]
        out.append(
            dict(
                arm=name,
                lr=d["lr"],
                step=d["base"] + 200,
                short_gate32=end["at32"]["64"]["32"],
                p32=a["32"],
                p64=a["64"],
                p32_fresh=b["32"],
                p64_fresh=b["64"],
                checks_p32_ge90=sum(t["32"] >= 90 for t in times),
                checks_p64_ge90=sum(t["64"] >= 90 for t in times),
                min_p32=min(t["32"] for t in times),
                median_p32=statistics.median(t["32"] for t in times),
                mean_p64_last5=statistics.mean(t["64"] for t in times[-5:]),
                H90=a["h90"],
                peak_training_MiB=d["training_peak_MiB"],
                peak_preclip_norm=max(norms),
                clipped_updates=sum(g > 1 for g in norms),
                max_rel_grad_err=max(x["relative_gradient_error"] for x in d["checks"]),
                min_grad_cosine=min(x["cosine"] for x in d["checks"]),
            )
        )
    for name, table in [("summary", out), ("curves", raw)]:
        with (root / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    print(
        "All six arms share the initial model, evaluation scores and 200 minibatches. Counts and depths verified."
    )
    print("Arm, validation at 32/64, fresh at 32/64, 32 checks >=90%, 64 checks >=90%, H90")
    for r in out:
        print(
            r["arm"],
            *(
                round(r[k], 2)
                for k in (
                    "p32",
                    "p64",
                    "p32_fresh",
                    "p64_fresh",
                    "checks_p32_ge90",
                    "checks_p64_ge90",
                    "H90",
                )
            ),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("data"))
    summary(p.parse_args().folder)
