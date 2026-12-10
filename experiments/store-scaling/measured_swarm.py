"""Compare observed 4B swarm settings with solo budget policies at the same empirical score."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np

from token_plots import COLORS, MARKERS, MODELS, SETS, SIZES, SOURCE, matched_means, ratio_axis
from report import write_rows

OUT = Path(__file__).resolve().parent / "token-plots"
CAPS = (96, 384, 1536, 6144)
BANDS = [(0, 10), (10, 30), (30, 50), (50, 70), (70, 90), (90, 101)]


def read_cells():
    blocks = defaultdict(lambda: defaultdict(dict))
    with (SOURCE / "trials.csv").open() as f:
        for r in csv.DictReader(f):
            key = int(r["stores"]), r["system"], int(r["cap"])
            group = blocks[key][int(r["gid"])]
            assert r["kind"] not in group
            group[r["kind"]] = (float(r["accuracy"]), float(r["usd"]), float(r["seconds"]),
                                int(r["input_tokens"]), int(r["output_tokens"]))
    cells = defaultdict(dict)
    raw = []
    # One draw per ledger, carrying its three related questions and all configurations together.
    rng = np.random.default_rng(2823)
    draws = {s: rng.integers(0, 24, size=(4000,24)) for s in SIZES}
    for (stores, system, cap), groups in blocks.items():
        assert sorted(groups) == list(range(1,25))
        for subset in SETS:
            kinds = [k for k in SETS if k != "all"] if subset == "all" else [subset]
            by_group = [[groups[g][k] for k in kinds] for g in sorted(groups)]
            cell = [r for group in by_group for r in group]
            cells[subset,stores,system][cap] = cell
            scores = np.mean([[r[0] for r in group] for group in by_group], axis=1)
            lo, hi = np.quantile(scores[draws[stores]].mean(axis=1), [.025,.975])
            raw.append(dict(subset=subset, stores=stores, system=system, output_cap=cap,
                            questions=len(cell), independent_ledgers=len(groups), mean_accuracy=scores.mean(),
                            ledger_bootstrap_lo=lo, ledger_bootstrap_hi=hi,
                            mean_tokens=mean(r[3]+r[4] for r in cell), median_seconds=median(r[2] for r in cell)))
    assert len(blocks) == 64 and len(raw) == 256
    return cells, raw


def matching_points(cells):
    points = []
    for subset in SETS:
        for stores in SIZES:
            for width in MARKERS:
                for cap, swarm in sorted(cells[subset,stores,f"team{width}"].items()):
                    a = mean(r[0] for r in swarm)
                    if a == 0:
                        continue
                    lower, upper = next((lo,hi) for lo,hi in BANDS if lo <= 100*a < hi)
                    swarm_tokens = mean(r[3]+r[4] for r in swarm)
                    swarm_time = median(r[2] for r in swarm)
                    for model, label in MODELS.items():
                        solo = cells[subset,stores,model]
                        # Prefer a directly measured match, including flat sections of the score curve.
                        same = sorted(b for b, cell in solo.items()
                                      if math.isclose(mean(r[0] for r in cell),a,abs_tol=1e-12))
                        observed = bool(same)
                        fit = matched_means({same[0]:solo[same[0]]} if same else solo,a)
                        if fit is None:
                            continue
                        low_score = mean(r[0] for r in solo[fit["low_cap"]])
                        high_score = mean(r[0] for r in solo[fit["high_cap"]])
                        f = fit["high_fraction"]
                        assert math.isclose(a,(1-f)*low_score+f*high_score,abs_tol=1e-12)
                        points.append(dict(subset=subset,stores=stores,band_low_pct=lower,band_high_pct=upper,
                                           measured_swarm_accuracy=a,solo=label,workers=width,swarm_cap=cap,
                                           questions=len(swarm),measured_swarm_tokens=swarm_tokens,
                                           measured_swarm_seconds=swarm_time,solo_tokens=fit["total"],
                                           solo_seconds=fit["seconds"],solo_over_swarm_tokens=fit["total"]/swarm_tokens,
                                           solo_over_swarm_time=fit["seconds"]/swarm_time,solo_directly_observed=observed,
                                           solo_low_cap=fit["low_cap"],solo_low_accuracy=low_score,
                                           solo_high_cap=fit["high_cap"],solo_high_accuracy=high_score,solo_high_fraction=f))
    return points


def coverage_figure(raw):
    scores = {(r["stores"],r["system"],r["output_cap"]):r["mean_accuracy"] for r in raw if r["subset"]=="all"}
    systems = [*(f"team{w}" for w in MARKERS), *MODELS]
    names = [*(f"4B × {w} workers" for w in MARKERS), *MODELS.values()]
    cmap = LinearSegmentedColormap.from_list("observed",["#f3f6f7","#c8e2df","#57ada3","#005d61","#0b3543"])
    fig,axes=plt.subplots(1,2,figsize=(10.3,5.3),sharey=True)
    fig.subplots_adjust(left=.19,right=.965,top=.76,bottom=.16,wspace=.09)
    fig.text(.045,.926,"Where the experiment has accuracy coverage",fontsize=20,weight="bold",color="#1c3242")
    fig.text(.045,.858,"Measured mean score (%) at each output-token cap · 72 questions from 24 ledgers per cell",
             fontsize=10.5,color="#425f68")
    for ax,stores in zip(axes,SIZES):
        values=np.array([[scores[stores,m,b] for b in CAPS] for m in systems])
        ax.imshow(values,cmap=cmap,norm=Normalize(0,1),aspect="auto")
        ax.set_title(f"{stores} stores",fontsize=12,weight="bold",loc="left",pad=7)
        ax.set_xticks(range(4),[f"{x:,}" for x in CAPS])
        ax.set_yticks(range(8),names)
        ax.set_xticks(np.arange(-.5,4,1),minor=True); ax.set_yticks(np.arange(-.5,8,1),minor=True)
        ax.grid(which="minor",color="white",lw=1.5)
        ax.axhline(3.5,color="#566d76",lw=1.6)
        ax.tick_params(which="both",length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Output-token cap",labelpad=7)
        for i in range(8):
            for j in range(4):
                v=100*values[i,j]
                ax.text(j,i,f"{v:.1f}".removesuffix(".0"),ha="center",va="center",fontsize=10,
                        color="white" if values[i,j]>.57 else "#223946")
    fig.text(.045,.038,"Each swarm also has one 4B merger. All eight systems answered the same questions within each store count.",
             fontsize=9,color="#425f68")
    fig.savefig(OUT/"measured-score-grid.png",dpi=165,facecolor="white")
    plt.close(fig)


def band_figure(points, subset, bands, name):
    n=len(bands)
    fig,axes=plt.subplots(n,2,figsize=(10.7,2.28*n+2.7),squeeze=False,sharex=True,sharey=True)
    height=fig.get_figheight()
    fig.subplots_adjust(left=.105,right=.969,top=1-1.86/height,bottom=1.14/height,hspace=.45,wspace=.13)
    fig.text(.055,1-.34/height,"Token and time ratios at measured swarm scores",fontsize=19,weight="bold",color="#1c3242")
    fig.text(.055,1-.64/height,
             f"{SETS[subset]} · {'72' if subset=='all' else '24'} questions per setting · Gemma 3 4B workers and merger",
             fontsize=10.5,color="#425f68")
    handles=[Line2D([],[],lw=3,color=COLORS[k],label=label) for k,label in MODELS.items()]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.047,1-.73/height),ncol=4,
               frameon=False,fontsize=9.2,columnspacing=1.6,handlelength=1.6)
    sizes=[Line2D([],[],linestyle="none",marker=m,color="#4d6570",label=f"{w} workers") for w,m in MARKERS.items()]
    fig.legend(handles=sizes,loc="upper left",bbox_to_anchor=(.047,1-1.01/height),ncol=4,
               frameon=False,fontsize=9,columnspacing=1.3,handlelength=1.3)
    for j,stores in enumerate(SIZES):
        for i,(low,high) in enumerate(bands):
            ax=axes[i,j]
            group=[r for r in points if (r["subset"],r["stores"],r["band_low_pct"])==(subset,stores,low)]
            measured=len({(r["workers"],r["swarm_cap"]) for r in group})
            shown_band=f"{low}–<{high}%" if low else "above 0%, below 10%"
            ax.set_title(f"{stores} stores  ·  {shown_band} accuracy",loc="left",fontsize=11.5,weight="bold",pad=5)
            ax.set_xscale("log");ax.set_yscale("log")
            ax.set_xlim(.31,3.6);ax.set_ylim(.051,1.34)
            ratio_axis(ax.xaxis,ax.get_xlim());ratio_axis(ax.yaxis,ax.get_ylim())
            ax.grid(lw=.65,color="#dce3e6");ax.set_axisbelow(True)
            ax.axhline(1,ls="--",lw=1,color="#80919a");ax.axvline(1,ls="--",lw=1,color="#80919a")
            ax.spines[["top","right"]].set_visible(False)
            for k,label in MODELS.items():
                for r in group:
                    if r["solo"]==label:
                        ax.plot(r["solo_over_swarm_time"],r["solo_over_swarm_tokens"],
                                marker=MARKERS[r["workers"]],linestyle="none",ms=7,
                                color=COLORS[k],mec="white",mew=.6)
                        if r["solo_directly_observed"]:
                            ax.plot(r["solo_over_swarm_time"],r["solo_over_swarm_tokens"],
                                    marker="o",linestyle="none",ms=11,mfc="none",mec="#263943",mew=.8)
            annotation=f"{measured} measured swarm setting{'s' if measured!=1 else ''}"
            ax.text(.022,.96,annotation,transform=ax.transAxes,ha="left",va="top",
                    fontsize=9,color="#435d6b",bbox=dict(fc="white",ec="none",pad=1))
            if i==n-1:ax.set_xlabel("Solo time / swarm time")
            if j==0:ax.set_ylabel("Solo tokens / swarm tokens")
    footer=("Across all question types, no swarm mean reached 30%." if subset=="all" else
            "On category averages, no swarm mean reached 70%.")
    fig.text(.055,.40/height,footer+"  Timing includes provider retries.",fontsize=9,color="#425f68")
    method=("Each solo estimate mixes two tested output caps to match the measured swarm score." if subset=="all" else
            "Circled points matched at a tested solo cap. Other solo estimates mix two tested caps to match the swarm score.")
    fig.text(.055,.17/height,method,
             fontsize=9,color="#425f68")
    fig.savefig(OUT/name,dpi=165,facecolor="white")
    plt.close(fig)


def main():
    cells,raw=read_cells()
    points=matching_points(cells)
    OUT.mkdir(exist_ok=True)
    write_rows(OUT/"observed-settings.csv",raw,list(raw[0]))
    write_rows(OUT/"observed-swarm-ratios.csv",points,list(points[0]))
    coverage_figure(raw)
    band_figure(points,"all",BANDS[:2],"measured-swarm-bands.png")
    band_figure(points,"average",BANDS[1:4],"measured-average-bands.png")


if __name__=="__main__":
    main()
