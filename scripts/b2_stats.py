"""Paired test-drive analysis of frozen A2 and B2 checkpoints."""
from pathlib import Path
import argparse
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.matching import match_one_to_one

MODELS = ["a2", "b42", "b123", "b2026"]
HEIGHTS = [0, 25, 40, 70, np.inf]


def threshold(scores, flags, budget):
    """Highest score threshold attaining maximal TP under the FP count budget."""
    curve = pd.DataFrame({"score": scores, "tp": flags})
    curve["fp"] = 1 - curve.tp
    totals = curve.groupby("score", sort=True)[["tp", "fp"]].sum().iloc[::-1].cumsum()
    valid = totals[totals.fp <= budget]
    if valid.empty or valid.tp.max() == 0:
        return np.nextafter(1., 2.)
    return float(valid.tp.idxmax())


def replay(path, frames, targets):
    # Only use trusted locally generated prediction files.
    with path.open("rb") as f:
        pred = pickle.load(f)
    if set(frames) != set(pred):
        raise ValueError(f"Frame mismatch in {path}")
    scores, flags, hit_scores = [], [], {}
    for fid in frames:
        g, boxes, ignore = targets[fid]
        p = pred[fid]
        sc = np.asarray(p["car_conf"], float)
        m = match_one_to_one(p["car_boxes"], sc, boxes, ignore)
        scores.extend(sc[m["pred_label"] != "ignore"])
        flags.extend((m["pred_label"][m["pred_label"] != "ignore"] == "tp").astype(int))
        for key, j in zip(g, m["gt_match_pred"]):
            hit_scores[(fid, key)] = sc[j] if j >= 0 else -1.
    return np.array(scores), np.array(flags), hit_scores


def paired(drives, group, hits, weights):
    # All drives including those with zero GT in the stratum are drawn together.
    d = len(weights[0])
    counts = np.column_stack([np.bincount(drives[group], weights=c[group], minlength=d)
                              for c in [np.ones(len(drives)), *hits.T]])
    rows = []
    if not counts[:, 0].sum():
        return rows
    sums = np.vstack((counts.sum(0), weights @ counts))
    sums = sums[sums[:, 0] > 0]
    recall = sums[:, 1:] / sums[:, :1]
    comparisons = [(name, recall[:, i]) for i, name in enumerate(MODELS)]
    comparisons.append(("B_mean", recall[:, 1:].mean(axis=1)))
    comparisons += [(name + "-a2", values - recall[:, 0]) for name, values in comparisons[1:]]
    for i in range(1, 4):
        for j in range(i+1, 4):
            comparisons.append((MODELS[j]+"-"+MODELS[i], recall[:, j]-recall[:, i]))
    for label, values in comparisons:
        lo, hi = np.quantile(values[1:], [.025, .975]) if len(values)>1 else [np.nan]*2
        n = (counts[:, 0] > 0).sum()
        rows.append(dict(comparison=label, gt=int(sums[0, 0]), drives=n, valid=len(values)-1,
                         sparse=n<10 or sums[0, 0]<50, estimate=values[0], lo=lo, hi=hi))
    return rows


def adjusted(l2):
    rates = l2.groupby(["height", "conflict"], observed=True).miss.mean().unstack()
    rates = rates.reindex(columns=[False, True]).dropna()
    support = l2[l2.height.isin(rates.index)]
    if support.empty:
        return np.nan, np.nan, 0
    raw = support.groupby("conflict").miss.mean()
    weights = support.height.value_counts(normalize=True).reindex(rates.index)
    return raw[True]-raw[False], (weights*(rates[True]-rates[False])).sum(), len(support)


def failures(path, obj, out):
    diag = pd.read_csv(path/"diagnostics/objects.csv", dtype={"image_id":str})
    diag = diag.rename(columns={"object_idx":"gt_id"}).set_index(["image_id","gt_id"])
    if not diag.index.sort_values().equals(obj.index) or not np.array_equal(
            diag.loc[obj.index, "detected"], obj.detected):
        raise ValueError("Diagnostic GT mismatch")
    x = diag.join(obj[["bbox_h","confidence","matched_iou","drive"]])
    x["height"] = pd.cut(x.bbox_h, HEIGHTS, right=False)
    x["miss"] = x.detected == 0
    x["conflict"] = x.tal_shared > 0
    x["low"] = x.reason == "low_score"
    x["low_iou70_available"] = x.low & (x.best_iou_any >= .7)
    x["high_score_weak_location"] = x.miss & (x.best_iou_conf25 >= .1) & (x.best_iou_conf25 < .5)
    x["lost_all"] = (x.tal_before>0) & (x.tal_after==0)
    x.groupby(["height","occlusion","conflict"],observed=True).agg(
        gt=("detected","size"), drives=("drive","nunique"), missed=("miss","sum"),
        miss_rate=("miss","mean"), low=("low","sum"), lost=("lost_all","sum")
    ).to_csv(out/f"{path.name}_cells.csv")
    x.groupby(["reason","high_score_weak_location","conflict","low_iou70_available"]).size().to_csv(
        out/f"{path.name}_joint.csv", header=["gt"])
    raw, adj, n = adjusted(x[x.occlusion==2])
    grid = pd.read_csv(path/"diagnostics/val_grid.csv")
    def fp(c):
        return grid[np.isclose(grid.nms,.7)&np.isclose(grid.conf,c)].fp.item()
    trace = pd.read_csv(path/"full/assignment.csv").drop_duplicates("epoch",keep="last")
    small = x[(x.occlusion==2)&(x.bbox_h<40)]
    return dict(low_share=x[x.miss].low.mean(), low_count=x.low.sum(),
                low_with_iou70=x.low_iou70_available.sum(), low_with_weak=(x.low & x.high_score_weak_location).sum(),
                small_L2_miss=small.miss.mean(), small_L2_low=small.low.sum(),
                val_FP_change_025_to_010=fp(.10)-fp(.25), L2_common_gt=n,
                conflict_gap_raw=raw, conflict_gap_adjusted=adj,
                training_shared=trace.shared_anchors.sum()/trace.positive_anchors.sum(),
                TP_score_iou_corr=x.confidence.corr(x.matched_iou)), x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT/"experiments/b2")
    parser.add_argument("--manifest",type=Path,default=ROOT/"configs/b2/manifest.csv")
    args=parser.parse_args()
    out=args.root/"report"
    out.mkdir(exist_ok=True, parents=True)
    info=pd.read_csv(args.manifest,dtype={"image_id":str}).set_index("image_id")
    if not info.index.is_unique or info.drive.isna().any() or info.groupby("drive").split.nunique().max()!=1:
        raise ValueError("Drive leakage")
    test=info[info.split=="test"]
    val=info[info.split=="val"]
    meta=pd.read_csv(ROOT/"data/metadata/objects_metadata.csv",dtype={"image_id":str})
    coords=["x1","y1","x2","y2"]
    targets={}
    for fid, frame in meta.groupby("image_id"):
        if fid not in test.index and fid not in val.index:
            continue
        cars=frame[frame.type=="Car"]
        targets[fid]=(cars.object_idx, cars[coords].values,
                      frame[frame.type.isin(["Van","DontCare"])][coords].values)
    vs={m:replay(args.root/m/"predictions_val.pkl",val.index,targets)[:2] for m in MODELS}
    s,t=vs["b42"]
    budget=int(((s>=.25)&(t==0)).sum())
    cut={m:threshold(*vs[m], budget) for m in MODELS}
    pd.DataFrame({"threshold":cut,"budget_fp":budget,"val_images":len(val)}).to_csv(out/"cuts.csv")
    summary, groups, plots = [], [], []
    fixed, matched = [], []
    for m in MODELS:
        path=args.root/m
        obj=pd.read_csv(path/"per_object_results.csv",dtype={"image_id":str}).set_index(
            ["image_id","gt_id"]).sort_index()
        if not obj.index.is_unique:
            raise ValueError("Duplicate GT keys")
        obj["drive"]=obj.index.get_level_values(0).map(test.drive)
        if m=="a2":
            first=obj
        attrs=["bbox_h","bbox_w","truncation","occlusion","drive"]
        pd.testing.assert_frame_equal(first[attrs],obj[attrs])
        sc,flags,hits=replay(path/"predictions_test.pkl",test.index,targets)
        hs=pd.Series(hits).sort_index()
        if not hs.index.equals(obj.index) or not np.array_equal(hs>=.25,obj.detected):
            raise ValueError("Operating point mismatch")
        fixed.append(obj.detected.to_numpy())
        matched.append((hs>=cut[m]).to_numpy())
        row=pd.read_csv(path/"overall_metrics.csv").iloc[0].to_dict()
        bench=pd.read_csv(path/"inference_benchmark.csv").select_dtypes("number").iloc[0].to_dict()
        v,f=vs[m]
        row.update(bench, model=m, threshold=cut[m], val_FPPI=((v>=cut[m])&(f==0)).sum()/len(val),
                   test_FPPI=((sc>=cut[m])&(flags==0)).sum()/len(test), matched_recall=matched[-1].mean())
        for name, mask in [("L2",obj.occlusion==2),("small_L2",(obj.occlusion==2)&(obj.bbox_h<40))]:
            row[name+"_recall"]=obj.detected[mask].mean()
            row[name+"_budget_recall"]=np.mean(matched[-1][mask]) if mask.any() else np.nan
        if m!="a2":
            data,x=failures(path,obj,out)
            row.update(data)
            plots.append(x.assign(model=m))
        summary.append(row)
    table=pd.DataFrame(summary).set_index("model")
    table["FPPI_gap_vs_val_budget"]=table.test_FPPI-budget/len(val)
    table["FPPI_gap_vs_ref"]=table.test_FPPI-table.loc["b42","test_FPPI"]
    table["outside_tolerance"]=(table.FPPI_gap_vs_ref.abs()>.02).astype(int)
    table.to_csv(out/"by_model.csv")
    means=table.iloc[1:].agg(["mean","std"]).T
    means.to_csv(out/"seed_summary.csv")
    drives=pd.Index(test.drive.unique())
    code=drives.get_indexer(first.drive)
    weights=np.random.default_rng(42).multinomial(len(drives),np.full(len(drives),1/len(drives)),size=10000)
    masks={"overall":np.ones(len(first),bool),"L1+L2":first.occlusion.isin([1,2]),
           "L2_small":(first.occlusion==2)&(first.bbox_h<40)}
    near=args.manifest.with_name("near_test.txt")
    if near.exists():
        flagged=set(near.read_text().split())
        if not flagged.issubset(set(test.index)):
            raise ValueError("Invalid similarity mask")
        ok=~first.index.get_level_values(0).isin(flagged)
        masks.update({"excluding_near":ok,"small_L2_excluding_near":ok & masks["L2_small"]})
    masks.update({f"L{k}":first.occlusion==k for k in range(4)})
    for mode,h in [("fixed",fixed),("val_budget",matched)]:
        for label,mask in masks.items():
            for row in paired(code,np.asarray(mask),np.column_stack(h),weights):
                groups.append(dict(mode=mode,group=label,**row))
    frame=pd.DataFrame(groups)
    frame.to_csv(out/"paired.csv", index=False)
    figure(frame,pd.concat(plots),out)
    (out/"summary.md").write_text("# B2 seed estimates\n\n"+means.to_markdown(floatfmt=".5f")+
        "\n\n## Paired recall differences (B mean minus A2)\n\n"+
        frame[frame.comparison=="B_mean-a2"].to_markdown(index=False,floatfmt=".5f")+
        "\n\nSee docs/B2_STATS.md for estimands. Always compare achieved FPPI in by_model.csv.\n")


def figure(frame,diag,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,(mode,g) in zip(axes,frame[frame.comparison=="B_mean-a2"].groupby("mode")):
        y=np.arange(len(g))
        ax.hlines(y,g.lo*100,g.hi*100)
        ax.scatter(g.estimate*100,y)
        ax.axvline(0,color=".6")
        ax.set_yticks(y,g.group)
        ax.set(title=mode,xlabel="Recall gain (pp), paired 95% CI")
    fig.savefig(out/"paired.pdf")
    fig.savefig(out/"paired.png",dpi=300)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3),layout="constrained")
    for m,x in diag.groupby("model"):
        for ax,key in zip(axes[:2],["confidence","matched_iou"]):
            ax.hist(x[key].dropna(),bins=np.linspace(0,1,21),histtype="step",label=m)
            ax.set(xlabel=key,ylabel="TP count")
        means=x.groupby(pd.cut(x.confidence,np.linspace(.2,1,17)),observed=True).matched_iou.mean()
        axes[2].plot(means.index.categories.mid[means.index.codes],means,label=m)
    axes[2].set(xlabel="Confidence bin center",ylabel="Mean IoU among TP")
    axes[0].legend()
    fig.savefig(out/"quality.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
