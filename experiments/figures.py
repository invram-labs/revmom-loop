"""Validate reported means and generate the two depth-sweep figures from public tables."""
from pathlib import Path
import argparse
import csv
from statistics import mean

HERE = Path(__file__).resolve().parent
DEPTHS = (8, 16, 32, 64, 128)


def read(file):
    with (HERE / file).open(newline="") as fh:
        return list(csv.DictReader(fh))


def data():
    tracking = read("tracking/tables/by_seed.csv")
    lm = read("language/tables/scores.csv")
    assert len(tracking) == 90 and len(lm) == 40
    def curves(table, method, field, seeds, schedule=None):
        def get(seed, depth):
            rows = [r for r in table if r.get("arm", r.get("method")) == method
                    and r.get("schedule") == schedule and int(r["seed"]) == seed
                    and int(r["loops"]) == depth]
            assert len(rows) == 1
            return float(rows[0][field])
        return [[get(seed, depth) for depth in DEPTHS] for seed in seeds]

    t = {m: curves(tracking, m, "h90", (42, 777, 2026), "rerun")
         for m in ["full", "trunc_time", "trunc_step"]}
    w = {m: curves(lm, m, "perplexity", (31415, 27182))
         for m in ["reversible", "reference", "trunc8_time", "trunc8_step"]}
    av = lambda d: {m: [mean(x) for x in zip(*v)] for m, v in d.items()}
    tm, wm = av(t), av(w)
    gains = lambda y: [x[-1] - x[-2] for x in y]
    assert gains(t["full"]) == [25, 38, 13]
    assert gains(t["trunc_time"]) == [6, 3, 0]
    assert all(y.index(min(y)) == 1 for v in w.values() for y in v)
    assert max(abs(x/y - 1) for x,y in zip(wm["reversible"], wm["reference"])) < .0073
    for table in (tm, wm):
        for method, values in table.items():
            print(method, *[round(v, 2) for v in values])
    return t, tm, w, wm


def generate(folder):
    t, tm, w, wm = data()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.0,
                         "axes.spines.right":False, "axes.spines.top":False,
                         "axes.edgecolor":"#A6B5C3", "axes.labelcolor":"#142F46",
                         "xtick.color":"#324C60", "ytick.color":"#324C60",
                         "axes.titleweight":"bold", "axes.titlecolor":"#122D43",
                         "axes.titlesize":9.0, "pdf.fonttype":42, "axes.linewidth":.65})
    teal, orange, blue, grey = "#00756D", "#BC490E", "#255D97", "#606B80"
    folder.mkdir(exist_ok=True, parents=True)
    for name, left, right in [
        ("tracking", "A    Mean 90% horizon", "B    Horizon by seed"),
        ("language", "A    Validation perplexity", "B    Full-gradient comparison")]:
        track = name == "tracking"
        fig,(a,b) = plt.subplots(1,2,figsize=(7.12,2.24), gridspec_kw={"width_ratios":[1.23,1]})
        fig.subplots_adjust(left=.070,right=.977,bottom=.261,top=.846,wspace=.285)
        for ax,title in [(a,left),(b,right)]:
            ax.set_title(title,loc="left",pad=7)
            ax.tick_params(length=0,pad=4,labelsize=8)
            ax.grid(axis="y", color="#DDE5EB",lw=.65)
            ax.set_axisbelow(True)
        a.set_xticks(range(5),DEPTHS)
        a.set_xlim(-.17,4.18)
        a.axvspan(3.5,4.18,color="#E7F2F1",zorder=-2)
        a.set_xlabel("Inference loops",labelpad=4)
        a.set_yticks([0,25,50,75,100] if track else [250,300,350,400,450])
        a.set_ylim((0,112) if track else (220,480))
        styles=[(teal,"o","-","RevMomLoop"),(orange,"s","--","Trunc-8, equal time"),
                (grey,"^",":","Trunc-8, equal updates")]
        if track:
            series = [tm["full"],tm["trunc_time"],tm["trunc_step"]]
            b.set_ylim(40,117)
            b.set_yticks([40,60,80,100])
            b.set_xticks([0,1],["64 loops","128 loops"])
            b.set_xlim(-.13,1.19)
            for idx,m in enumerate(["full","trunc_time"]):
                for j,v in enumerate(t[m]):
                    col,marker,style,_=styles[idx]
                    b.plot([0,1],v[-2:],lw=1.25,ls=style,color=col,marker=marker,ms=3.5)
                    off = 3 if (idx==1 and j==0) else (-3 if idx==1 and j==2 else 0)
                    b.text(1.04,v[-1]+off,str(int(v[-1])),ha="left",va="center",fontsize=7.4,color=col)
            b.set_xlabel("Same frozen weights",labelpad=4)
        else:
            series = [wm["reversible"],wm["trunc8_time"],wm["trunc8_step"]]
            delta = [(x/y-1)*100 for x,y in zip(wm["reversible"],wm["reference"])]
            b.bar(range(5),delta,color=blue,width=.54)
            b.set_ylim(0,1.00)
            b.set_yticks([0,.25,.5,.75,1],["0%",".25%",".50%",".75%","1%"])
            b.set_xticks(range(5),DEPTHS)
            b.set_xlabel("Inference loops",labelpad=4)
            for x,h in enumerate(delta):
                b.text(x,h+.04,f"{h:.2f}%",ha="center",color=blue,fontsize=7.3)
        for values,(color,marker,style,label) in zip(series,styles):
            a.plot(range(5),values,color=color,ls=style,lw=1.65,marker=marker,ms=4,label=label)
        fig.legend(*a.get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,
                   bbox_to_anchor=(.5,-.013),handlelength=2.6,columnspacing=2.0,fontsize=8)
        fig.savefig(folder/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("plots"))
    p.add_argument("--check",action="store_true",help="Check values without plotting.")
    args=p.parse_args()
    if args.check:
        data()
    else:
        generate(args.out)
