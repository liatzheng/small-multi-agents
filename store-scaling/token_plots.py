"""Replot the store-ledger benchmark using actual token counts at matched mean scores."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter

from report import match, write_rows

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "full-results"
OUT = HERE / "token-plots"
MODELS = {"solo12": "Gemma 3 12B", "solo27": "Gemma 3 27B",
          "solo26": "Gemma 4 26B A4B", "solo31": "Gemma 4 31B"}
COLORS = dict(zip(MODELS, ("#007873", "#86508a", "#b5561b", "#3463a2")))
MARKERS = {2: "o", 4: "s", 8: "^", 16: "D"}
SETS = {"all": "All question types", "average": "Category averages",
        "customer_totals": "Totals by customer", "total": "Store totals"}
SYSTEMS = [*MODELS, *(f"team{w}" for w in MARKERS)]
SIZES = [8, 16]


def load_cells():
    cells = defaultdict(lambda: defaultdict(list))
    qids = defaultdict(set)
    with (SOURCE / "trials.csv").open() as f:
        for r in csv.DictReader(f):
            size, cap = int(r["stores"]), int(r["cap"])
            for subset in ("all", r["kind"]):
                key = (subset, size, r["system"])
                cell_ids = qids[key + (cap,)]
                assert r["qid"] not in cell_ids
                cell_ids.add(r["qid"])
                cells[key][cap].append((float(r["accuracy"]), float(r["usd"]), float(r["seconds"]),
                                        int(r["input_tokens"]), int(r["output_tokens"])))
    for (subset,size,model,cap), ids in qids.items():
        assert ids == qids[subset,size,"solo12",96]
        assert len(ids) == (72 if subset == "all" else 24)
    return cells


def matched_means(cell, target):
    fit = match(cell, target)
    if fit is None:
        return None
    lo, hi, f = fit["low_cap"], fit["high_cap"], fit["high_fraction"]
    def mix(col):
        return (1-f)*mean(x[col] for x in cell[lo]) + f*mean(x[col] for x in cell[hi])
    assert math.isclose(mix(0), target, abs_tol=1e-12)
    inp, out = mix(3), mix(4)
    return dict(input=inp, output=out, total=inp+out, seconds=fit["seconds"],
                usd=fit["cost"], low_cap=lo, high_cap=hi, high_fraction=f)


def compare(cells, targets):
    points, support = [], []
    for target in targets:
        for subset in SETS:
            for size in SIZES:
                fits = {}
                for system in SYSTEMS:
                    cell = cells[subset,size,system]
                    fits[system] = matched_means(cell, target)
                    means = [mean(x[0] for x in rows) for rows in cell.values()]
                    support.append(dict(target=target, subset=subset, stores=size, system=system,
                                        min_observed_mean_accuracy=min(means), max_observed_mean_accuracy=max(means),
                                        target_supported=fits[system] is not None))
                for model in MODELS:
                    for width in MARKERS:
                        solo, team = fits[model], fits[f"team{width}"]
                        if solo is None or team is None:
                            continue
                        row = dict(target=target, subset=subset, stores=size, solo=MODELS[model], workers=width)
                        for metric in ("total","input","output","seconds","usd"):
                            row[f"solo_{metric}"] = solo[metric]
                            row[f"swarm_{metric}"] = team[metric]
                            row[f"solo_over_swarm_{metric}"] = solo[metric]/team[metric]
                        for k in ("low_cap","high_cap","high_fraction"):
                            row[f"solo_{k}"], row[f"swarm_{k}"] = solo[k], team[k]
                        points.append(row)
    return points, support


def ceiling(support, subset, size):
    return max(r["max_observed_mean_accuracy"] for r in support
               if r["subset"] == subset and r["stores"] == size and r["system"].startswith("team"))


def ratio_axis(axis, limits):
    ticks = [v for exp in range(-3,4) for n in (1,2,5) if limits[0] <= (v := n*10.**exp) <= limits[1]]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v,pos: f"{v:g}×"))
    axis.set_minor_locator(NullLocator())


def draw_target(target, rows, support, slug, primary=False):
    present = {r["subset"] for r in rows}
    shown = ["all"] if primary else [k for k in SETS if k in present]
    if not shown:
        return draw_ceilings(target, support, slug)
    n = len(shown)
    fig, axes = plt.subplots(n, 2, figsize=(11.4, 3.45*n+2.0), squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=.086, right=.967, bottom=.84/(3.45*n+2.0),
                        top=1-1.57/(3.45*n+2.0), hspace=.50, wspace=.16)
    fig.suptitle(f"Token use at {target:.2%} mean accuracy".replace(".00%","%"), x=.052, y=.985,
                 ha="left", fontsize=19, weight="bold")
    caption = ("8- and 16-store ledgers · All four solo models and all four swarm sizes"
               if primary else "8- and 16-store ledgers · Each comparison uses the same questions and mean accuracy")
    if "all" not in present:
        caption = "Across all question types, swarm scores peak at 21.7% (8 stores) and 12.5% (16)."
    fig.text(.052,1-.54/(3.45*n+2.0),caption,ha="left",fontsize=10.5,color="#435d6b")
    handles = [Line2D([0],[0],lw=2.4,color=COLORS[k],label=v) for k,v in MODELS.items()]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.045,1-.67/(3.45*n+2.0)),
               ncol=4,frameon=False,fontsize=9.3,handlelength=1.8,columnspacing=1.5)
    sizes = [Line2D([0],[0],linestyle="none",marker=v,ms=6,color="#4d6170",label=f"{w} workers")
             for w,v in MARKERS.items()]
    fig.legend(handles=sizes,loc="upper left",bbox_to_anchor=(.045,1-.97/(3.45*n+2.0)),
               ncol=4,frameon=False,fontsize=9,handlelength=1.0,columnspacing=1.5)
    for i,subset in enumerate(shown):
        for j,size in enumerate(SIZES):
            ax=axes[i,j]
            panel=[r for r in rows if r["subset"]==subset and r["stores"]==size]
            ax.set_title(f"{size} stores  ·  {SETS[subset]}",loc="left",fontsize=11.5,weight="bold",pad=6)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.axhline(1,ls=(0,(4,3)),color="#81909b",lw=1)
            ax.axvline(1,ls=(0,(4,3)),color="#81909b",lw=1)
            ax.grid(color="#dce3e6",lw=.7); ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
            for key, model in MODELS.items():
                series={r["workers"]:r for r in panel if r["solo"]==model}
                if not series:
                    continue
                # Missing widths break the line, and each symbol is a measured width.
                ax.plot([series[w]["solo_over_swarm_seconds"] if w in series else math.nan for w in MARKERS],
                        [series[w]["solo_over_swarm_total"] if w in series else math.nan for w in MARKERS],
                        lw=1.7,color=COLORS[key],zorder=2)
                for w,r in series.items():
                    ax.plot(r["solo_over_swarm_seconds"],r["solo_over_swarm_total"],marker=MARKERS[w],
                            linestyle="none",ms=6.2,mec="white",mew=.7,color=COLORS[key],zorder=3)
            if not panel:
                ax.text(.5,.53,"No matched comparison\nHighest swarm mean "+f"{ceiling(support,subset,size):.1%}",
                        transform=ax.transAxes,ha="center",va="center",fontsize=10,
                        bbox=dict(facecolor="white",edgecolor="none",alpha=.93),color="#435d6b")
            if i==n-1: ax.set_xlabel("Solo time / swarm time")
            if j==0: ax.set_ylabel("Solo tokens / swarm tokens")
    display=[r for r in rows if r["subset"] in shown]
    for col,axis,setlim in [("solo_over_swarm_seconds",axes[0,0].xaxis,axes[0,0].set_xlim),
                            ("solo_over_swarm_total",axes[0,0].yaxis,axes[0,0].set_ylim)]:
        vals=[1]+[r[col] for r in display]
        lim=min(vals)/1.23,max(vals)*1.25
        setlim(*lim); ratio_axis(axis,lim)
    fig.text(.052,.22/(3.45*n+2.0),"Mean input + output tokens per question, including the 4B merger. Time is median end-to-end latency, including retries.",
             fontsize=9,color="#435d6b")
    fig.savefig(OUT/f"{slug}.png",dpi=165,facecolor="white")
    plt.close(fig)


def draw_ceilings(target, support, slug):
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.21,right=.97,bottom=.16,top=.72,wspace=.14)
    fig.suptitle(f"No swarm reached {target:.0%} mean accuracy",x=.052,y=.96,ha="left",fontsize=19,weight="bold")
    fig.text(.052,.845,"Highest observed mean at any tested token budget, across 2-, 4-, 8-, and 16-worker teams.",
             fontsize=10.5,color="#435d6b")
    for ax,size in zip(axes,SIZES):
        vals=[ceiling(support,k,size) for k in SETS]
        ax.barh(list(SETS.values()),vals,color=["#346381","#56877d","#90aaa1","#bbc8c2"],height=.52)
        for i,v in enumerate(vals):ax.text(v+.015,i,f"{v:.1%}",va="center",fontsize=10)
        ax.axvline(target,ls="--",color="#80547d",lw=1.4)
        ax.set_title(f"{size} stores",loc="left",weight="bold")
        ax.set_xlim(0,1); ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_xlabel("Highest swarm mean accuracy")
    axes[0].invert_yaxis()
    fig.savefig(OUT/f"{slug}.png",dpi=165,facecolor="white")
    plt.close(fig)


def draw_observed_bands(cells):
    # Keep exact matches on identical questions, then group the shared scores by band.
    rows = []
    for subset in SETS:
        for size in SIZES:
            for model,label in MODELS.items():
                for solo_cap, solo in cells[subset,size,model].items():
                    accuracy = mean(r[0] for r in solo)
                    for width in MARKERS:
                        for team_cap, team in cells[subset,size,f"team{width}"].items():
                            team_score = mean(r[0] for r in team)
                            if not math.isclose(accuracy, team_score, abs_tol=1e-12):
                                continue
                            center = next((c for c in (20,40,60,80) if c-10<=100*accuracy<c+10),None)
                            if center is None:
                                continue
                            solo_tokens=mean(r[3]+r[4] for r in solo)
                            team_tokens=mean(r[3]+r[4] for r in team)
                            solo_time=median(r[2] for r in solo)
                            team_time=median(r[2] for r in team)
                            rows.append(dict(band_center_pct=center,observed_mean_accuracy=accuracy,
                                             subset=subset,stores=size,questions=len(solo),solo=label,
                                             workers=width,solo_cap=solo_cap,swarm_cap=team_cap,
                                             solo_mean_tokens=solo_tokens,swarm_mean_tokens=team_tokens,
                                             solo_over_swarm_total=solo_tokens/team_tokens,
                                             solo_over_swarm_seconds=solo_time/team_time))
    write_rows(OUT/"observed-bands.csv",rows,list(rows[0]))
    fig,axes=plt.subplots(2,2,figsize=(11.2,6.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.965,bottom=.16,top=.78,wspace=.15,hspace=.54)
    fig.text(.055,.925,"Token use at equal observed accuracy",fontsize=20,weight="bold")
    fig.text(.055,.87,"Gemma 3 12B solo versus 4B swarms on category-average questions · 24 paired ledgers per store count",
             fontsize=10.5,color="#435d6b")
    for ax,c in zip(axes.flat,(20,40,60,80)):
        panel=[r for r in rows if r["band_center_pct"]==c]
        ax.set_title(f"{c}% band    ·    {c-10}% to <{c+10}%",loc="left",fontsize=13,weight="bold")
        ax.set_xlim(.8,2.55); ax.set_ylim(.035,1.20)
        ax.set_yscale("log")
        ax.grid(color="#dce3e6",lw=.7); ax.set_axisbelow(True)
        ax.axvline(1,ls="--",color="#81909b",lw=1)
        ax.axhline(1,ls="--",color="#81909b",lw=1)
        ax.spines[["top","right"]].set_visible(False)
        for r in panel:
            ax.plot(r["solo_over_swarm_seconds"],r["solo_over_swarm_total"],linestyle="none",
                    marker=MARKERS[r["workers"]],color="#007873",ms=7,mew=.7,mec="white")
        if panel:
            levels=sorted({(r["stores"],r["observed_mean_accuracy"]) for r in panel})
            detail="; ".join(f"{size} stores · both scored {a:.1%}" for size,a in levels)
            ax.text(.025,.91,detail,transform=ax.transAxes,fontsize=9,color="#435d6b",va="top",
                    bbox=dict(facecolor="white",edgecolor="none",pad=1))
            for width in sorted({r["workers"] for r in panel}):
                pts=[r for r in panel if r["workers"]==width]
                anchor=max(pts,key=lambda r:r["solo_over_swarm_seconds"])
                label=f"{width} workers" if len(pts)==1 else f"{width} workers\n{len(pts)} solo caps"
                ax.annotate(label,(anchor["solo_over_swarm_seconds"],anchor["solo_over_swarm_total"]),
                            xytext=(5,5),textcoords="offset points",color="#075c58",fontsize=9)
        else:
            ax.text(.50,.43,"No equal-score pair in this band",ha="center",transform=ax.transAxes,
                    color="#435d6b",fontsize=10,bbox=dict(facecolor="white",edgecolor="none"))
    axes[0,0].xaxis.set_major_locator(FixedLocator([1,1.5,2,2.5]))
    axes[0,0].yaxis.set_major_locator(FixedLocator([.05,.1,.2,.5,1]))
    for axis in (axes[0,0].xaxis,axes[0,0].yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}×")); axis.set_minor_locator(NullLocator())
    for ax in axes[:,0]: ax.set_ylabel("Solo tokens / swarm tokens")
    for ax in axes[1]: ax.set_xlabel("Solo time / swarm time")
    fig.text(.055,.038,"Each point uses two tested budgets with identical mean accuracy. Tokens include all inputs, outputs, and the 4B merger.",
             color="#435d6b",fontsize=9)
    fig.savefig(OUT/"observed-bands.png",dpi=165,facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    with (SOURCE/"matched-overlap.csv").open() as f:
        old=list(csv.DictReader(f))
    common, = {float(r["matched_accuracy"]) for r in old}
    targets = [common,.10,.15,.20,.40,.60,.80]
    cells=load_cells()
    draw_observed_bands(cells)
    points,support=compare(cells,targets)
    original={(int(r["stores"]),r["solo"],int(r["workers"])):r for r in old}
    primary=[r for r in points if r["subset"]=="all" and r["target"]==common]
    assert len(primary)==len(original)==32
    for r in primary:
        ref=original[r["stores"],r["solo"],r["workers"]]
        for a,b in [("solo_over_swarm_seconds","solo_over_swarm_time"),("solo_over_swarm_usd","solo_over_swarm_cost")]:
            assert math.isclose(r[a],float(ref[b]),rel_tol=1e-10)
    write_rows(OUT/"token-ratios.csv",points,list(points[0]))
    write_rows(OUT/"accuracy-support.csv",support,list(support[0]))
    for t in targets:
        rows=[r for r in points if r["target"]==t]
        slug="common-target" if t==common else f"accuracy-{round(100*t)}"
        draw_target(t,rows,[r for r in support if r["target"]==t],slug,primary=t==common)


if __name__=="__main__":
    main()
