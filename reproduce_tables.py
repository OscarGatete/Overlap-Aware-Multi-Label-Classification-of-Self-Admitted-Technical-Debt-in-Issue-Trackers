"""Print MCC per debt type and single-label results from the saved predictions.
Run from the repository root after runs/prepared.pkl has been built."""
import statistics as st
import numpy as np
import td_experiment_mod as m

df = m.pd.read_pickle("runs/prepared.pkl")
m.set_categories([c[2:] for c in df.columns if c.startswith("y_")])
SEEDS = {"shared": [42, 123, 2024], "shared_noweight": [42, 123, 2024],
         "binary": [42], "svm": [0], "softmax": [42, 123, 2024]}
PROJECTS = "camel chromium gerrit hadoop hbase impala thrift".split()
cols = list(range(m.C))


def top_type(scores):
    out = np.zeros(scores.shape, bool)
    out[np.arange(len(scores)), scores.argmax(1)] = True
    return out


def pooled(model, seed):
    truth, pred, forced = [], [], []
    for p in PROJECTS:
        split = df["split_lopo_" + p]
        Yv, Yt = m.Ymat(df[split == "val"]), m.Ymat(df[split == "test"])
        z = np.load(f"runs/preds/lopo_{p}/{model}_seed{seed}.npz")
        Pt = np.nan_to_num(z["test"])
        if model == "softmax":
            P = top_type(Pt)
        else:
            P = Pt > m.tune_thresholds(Yv, np.nan_to_num(z["val"]), cols)[0]
        truth.append(Yt)
        pred.append(P)
        forced.append(top_type(Pt))
    return np.vstack(truth), np.vstack(pred), np.vstack(forced)


def mean_sd(x):
    return f"{st.mean(x):.3f}" + (f" +/- {st.stdev(x):.3f}" if len(x) > 1 else "")


runs = {k: [pooled(k, s) for s in v] for k, v in SEEDS.items()}

print("MCC per type: shared | no weights | binary | SVM")
for i, name in enumerate(m.CATS):
    cells = [mean_sd([m.macro_mcc(Y, P, [i]) for Y, P, _ in runs[k]])
             for k in ("shared", "shared_noweight", "binary", "svm")]
    print(f"{name:14s}", " | ".join(cells))

print("\nSingle-label issues: macro-MCC | macro-F1 | micro-F1")
rows = [("Softmax (forced)", "softmax", 1), ("Shared (forced)", "shared", 2),
        ("Shared", "shared", 1), ("No weights", "shared_noweight", 1),
        ("Binary", "binary", 1), ("SVM", "svm", 1)]
for label, k, which in rows:
    res = []
    for run in runs[k]:
        one = run[0].sum(1) == 1
        res.append(m.eval_set(run[0][one], run[which][one], None, cols))
    print(f"{label:18s}", " | ".join(mean_sd([r[key] for r in res])
          for key in ("macro_mcc", "macro_f1", "micro_f1")))
