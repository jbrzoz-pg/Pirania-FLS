"""Compute paper tables for the improved (_imp) dataset from saved predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PRED = Path("frame_position_plots_imp/predictions")
OUT = Path("docs/imp_metrics")
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    "dataset_1.2Mhz_1.5m_imp",
    "dataset_1.2Mhz_2.5m_imp",
    "dataset_2.1Mhz_1.5m_imp",
    "dataset_2.1Mhz_2.5m_imp",
]
SHORT = {
    CONFIGS[0]: "1.2/1.5", CONFIGS[1]: "1.2/2.5",
    CONFIGS[2]: "2.1/1.5", CONFIGS[3]: "2.1/2.5",
}
MODELS = ["nano", "micro", "base", "large"]
BG = "background"


def object_of(name):
    return name if name == BG else name.split("_")[0]


def angle_of(name):
    if name == BG:
        return None
    a = int(name.split("_")[1])
    return 225 if a == 215 else a  # documented transcription fix


def angle_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


rows, pos_rows, rec_rows, tax_rows = [], [], [], []
pair_rows = []
own = {}

for config in CONFIGS:
    for model in MODELS:
        df = pd.read_csv(PRED / config / f"{model}.csv")
        df["correct"] = df["is_correct"].astype(bool)
        df["true_obj"] = df["class_name"].map(object_of)
        df["pred_obj"] = df["pred_class"].map(object_of)
        own[(config, model)] = df

        n = len(df)
        k = int(df["correct"].sum())
        obj = df[df["class_name"] != BG]
        bg = df[df["class_name"] == BG]
        lo, hi = wilson(k, n)
        classes = sorted(df["class_name"].unique())
        recalls = [df.loc[df["class_name"] == c, "correct"].mean() for c in classes]
        pred_bg = int((df["pred_class"] == BG).sum())
        bg_prec = (int(((df["class_name"] == BG) & (df["pred_class"] == BG)).sum())
                   / pred_bg) if pred_bg else 0.0
        rows.append(dict(
            config=SHORT[config], model=model, n=n, acc=k / n, acc_lo=lo, acc_hi=hi,
            acc_object=obj["correct"].mean(),
            acc_object_lo=wilson(int(obj["correct"].sum()), len(obj))[0],
            acc_object_hi=wilson(int(obj["correct"].sum()), len(obj))[1],
            object_level_acc=(df["true_obj"] == df["pred_obj"]).mean(),
            background_recall=bg["correct"].mean() if len(bg) else np.nan,
            background_precision=bg_prec,
            macro_f1=f1_score(df["class_name"], df["pred_class"], labels=classes,
                              average="macro", zero_division=0),
            balanced_acc=float(np.mean(recalls)),
            n_classes=len(classes),
        ))

        # position bins (object frames)
        p = obj.dropna(subset=["position"])
        edges = [0, 0.2, 0.8, 1.0]
        accs = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (p["position"] >= a) & (p["position"] <= b if b == 1.0 else p["position"] < b)
            accs.append(p.loc[m, "correct"].mean() if m.any() else np.nan)
        pos_rows.append(dict(
            config=SHORT[config], model=model,
            first=accs[0], central=accs[1], final=accs[2],
            mean_pos_passed=p.loc[p["correct"], "position"].mean(),
            mean_pos_failed=p.loc[~p["correct"], "position"].mean(),
        ))

        # per-class recall
        for c in classes:
            g = df[df["class_name"] == c]
            rec_rows.append(dict(config=SHORT[config], model=model, class_name=c,
                                 recall=g["correct"].mean(), n=len(g)))

        # error taxonomy (count weighted, per model later)
        err = df[~df["correct"]]
        for _, r in err.iterrows():
            t, pr = r["class_name"], r["pred_class"]
            if t == BG:
                cat = "bg_to_obj"
            elif pr == BG:
                cat = "obj_to_bg"
            elif r["true_obj"] != r["pred_obj"]:
                cat = "cross_object"
            else:
                d = angle_diff(angle_of(t), angle_of(pr))
                if d <= 45:
                    cat = "angle_le45"
                elif d <= 90:
                    cat = "angle_46_90"
                elif d <= 135:
                    cat = "angle_91_135"
                else:
                    cat = "angle_gt135"
            tax_rows.append(dict(config=SHORT[config], model=model, category=cat))

        # object->object pairs per config
        oo = err[(err["class_name"] != BG) & (err["pred_class"] != BG)]
        for (t, pr), cnt in oo.groupby(["class_name", "pred_class"]).size().items():
            pair_rows.append(dict(config=SHORT[config], model=model, true=t, pred=pr, count=int(cnt)))

met = pd.DataFrame(rows)
pos = pd.DataFrame(pos_rows)
rec = pd.DataFrame(rec_rows)
tax = pd.DataFrame(tax_rows)
pairs = pd.DataFrame(pair_rows)

met.to_csv(OUT / "metrics.csv", index=False)
pos.to_csv(OUT / "position.csv", index=False)
rec.to_csv(OUT / "class_recall.csv", index=False)
tax.to_csv(OUT / "taxonomy_raw.csv", index=False)
pairs.to_csv(OUT / "object_pairs.csv", index=False)

# taxonomy shares per model
tax_share = (tax.groupby(["model", "category"]).size()
             .unstack(fill_value=0))
tax_share = tax_share.div(tax_share.sum(1), axis=0) * 100
tax_share.to_csv(OUT / "taxonomy_share.csv")
print("TAXONOMY SHARE (%)\n", tax_share.round(1))

# recurrence
recur = []
for model in MODELS:
    d = pairs[pairs.model == model]
    total = d["count"].sum()
    recur_pairs = d.groupby(["true", "pred"]).agg(
        total=("count", "sum"), conds=("config", "nunique")).reset_index()
    rp = recur_pairs[recur_pairs.conds >= 2]
    recur.append(dict(model=model, obj_obj_errors=int(total),
                      recurring=int(rp["total"].sum()),
                      share=100 * rp["total"].sum() / total if total else 0,
                      n_pairs=len(rp)))
    for _, r in rp.sort_values("total", ascending=False).iterrows():
        per = d[(d.true == r["true"]) & (d.pred == r["pred"])].set_index("config")["count"]
        recur.append(dict(model=model, pair=f"{r['true']}->{r['pred']}",
                          total=int(r["total"]), conds=int(r["conds"]),
                          **{c: int(per.get(c, 0)) for c in SHORT.values()}))
    recur.append(dict(model=model, pair="__SUMMARY__"))
pd.DataFrame(recur).to_csv(OUT / "recurrence.csv", index=False)

print("\nMETRICS")
print(met[["config", "model", "acc", "acc_object", "object_level_acc",
           "background_recall", "background_precision", "macro_f1"]].round(3).to_string(index=False))
print("\nPOSITION")
print(pos.round(3).to_string(index=False))
print("\nRECURRENCE")
for r in recur:
    if r.get("pair") == "__SUMMARY__":
        print(r)
