"""Regenerate the SalUn figures embedded in the demo from the released test CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

demo = Path(__file__).resolve().parent
src = demo.parent / "results/03_final_evaluation"
out = demo / "frontend/app"
ink, teal, coral = "#14243a", "#087d68", "#c44735"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                     "ytick.color": ink, "font.size": 13})

def records(name):
    with (src / name).open(encoding="utf-8-sig") as handle:
        return [r for r in csv.DictReader(handle) if r["method"] == "salun"]

def save(fig, name):
    fig.savefig(out / name, dpi=200, facecolor="white")
    plt.close(fig)

def outcomes():
    rows = records("results.csv")
    targets = list(dict.fromkeys(r["target"] for r in rows))
    assert len(targets) == 5
    fields = ["target_rate", "reject_rate", "other_share"]
    means = []
    for target in targets:
        group = [r for r in rows if r["target"] == target]
        assert sorted(r["seed"] for r in group) == ["0", "1", "2"]
        means.append(np.mean([[float(r[f]) for f in fields] for r in group], axis=0))
    overall = np.mean(means, axis=0)
    np.testing.assert_allclose(overall, [float(records("across_seeds_summary.csv")[0][f+"_mean"])
                                        for f in fields], atol=2e-6)
    values = np.vstack([means, overall])*100
    np.testing.assert_allclose(values.sum(1), 100, atol=.001)
    assert not values[:,0].any()
    fig, ax = plt.subplots(figsize=(10,8))
    fig.subplots_adjust(left=.13,right=.96,bottom=.17,top=.78)
    fig.text(.04,.92,"SalUn  /  Target decisions",size=23,weight="bold")
    fig.text(.04,.86,"No target match passed the confidence threshold.",size=15)
    pos = np.array([5,4,3,2,1,-.45])
    left = np.zeros(6)
    for col, color, name in [(1,teal,"Rejected as unknown"),(2,coral,"Accepted as another identity")]:
        widths = values[:,col]
        ax.barh(pos,widths,left=left,height=.68,color=color,label=name)
        for y,x,w in zip(pos,left,widths):
            ax.text(x+w/2,y,f"{w:.2f}%",ha="center",va="center",color="white",weight="bold")
        left += widths
    ax.set(yticks=pos,yticklabels=targets+["Mean"],xlim=(0,100),xticks=[])
    ax.axhline(.27,color="#cad6df",lw=1)
    ax.tick_params(length=0,pad=10)
    ax.spines[:].set_visible(False)
    fig.legend(loc="lower center",bbox_to_anchor=(.5,.08),ncol=2,frameon=False)
    fig.text(.5,.04,"Official test  /  Three seeds per target  /  Equal weight per target",ha="center",size=12)
    save(fig,"salun-outcomes.png")

def matrix():
    with (src/"confusion_matrices/confusion_salun_aggregate.csv").open() as f:
        header,*rows = csv.reader(f)
    ids = header[1:]
    assert ids == [r[0] for r in rows] == [f"P{i:02}" for i in range(62)]
    counts = np.array([r[1:] for r in rows],dtype=int)
    summary = records("confusion_summary.csv")
    assert counts.sum() == sum(int(r["n_retain"]) for r in summary)
    assert counts.trace() == sum(int(r["correct_count"]) for r in summary)
    shares = counts/counts.sum(1,keepdims=True)*100
    fig,ax = plt.subplots(figsize=(13,13))
    fig.subplots_adjust(left=.09,right=.9,bottom=.10,top=.91)
    cmap = LinearSegmentedColormap.from_list("teal",["#f3f7fa","#86deca","#087d68","#102943"])
    im = ax.imshow(shares,cmap=cmap,vmin=0,vmax=100,interpolation="nearest")
    ticks = np.arange(len(ids))
    ax.set_xticks(ticks,ids,rotation=90,fontsize=8)
    ax.set_yticks(ticks,ids,fontsize=8)
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted identity before rejection",labelpad=11)
    ax.set_ylabel("True retained identity",labelpad=11)
    ax.spines[:].set_visible(False)
    fig.text(.04,.956,"SalUn  /  Retained identity confusion matrix",weight="bold",size=22)
    fig.text(.04,.922,f"Official test  /  15 runs  /  {counts.trace():,} correct out of {counts.sum():,} predictions  /  Each row sums to 100%")
    fig.colorbar(im,cax=fig.add_axes([.92,.29,.015,.45]),label="Share of row (%)")
    fig.text(.5,.019,"Each run excludes its deletion target from the true identities. The same image can appear across runs.",ha="center",size=12)
    save(fig,"salun-matrix.png")

if __name__ == "__main__":
    outcomes()
    matrix()

