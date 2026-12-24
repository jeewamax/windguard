"""E3: does attention entropy (AEWI) or its slope (TTE) really give early warning? Tested against simple references.
Also: random split versus chronological split, and how much the current row alone reveals the label."""
import sys, os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from windguard.data import *; from windguard.monitor import *; from e1_classifiers import prepare
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.ensemble import HistGradientBoostingClassifier as GB

def sustained(b, run=3, quiet=6):
    """Start positions of runs of >= run bad steps that follow >= quiet good steps."""
    b = np.nan_to_num(np.asarray(b, float), nan=9); n = len(b)
    return np.array([i for i in range(quiet, n - run) if (b[i:i + run] == 1).all() and (b[i - quiet:i] == 0).all()])
def next_wait(n, ev):
    w = np.full(n, np.inf); j = np.searchsorted(ev, np.arange(n), side="right"); ok = j < len(ev); w[ok] = ev[j[ok]] - np.arange(n)[ok]; return w

def main(path, e1, out):
    D = prepare(path); g, y, idx, te, tr = D["g"], D["y"], D["idx"], D["te"], D["tr"]; n = len(g); Z = np.load(f"{e1}/e1_preds.npz")
    mon = Monitor().fit(g[g.index < "2018-09-01"], g[(g.index >= "2018-09-01") & (g.index < "2018-11-01")]); st = mon.states(g)
    stop = np.where(st == 0, np.nan, (st == 4).astype(float)); rows, tte, res = [], [], {}
    for name, b in {"20% rule event": y, "Turbine stop": stop}.items():
        ev = sustained(b); w = next_wait(n, ev); b0 = np.nan_to_num(b, nan=9)
        quiet = pd.Series(b0 == 0).rolling(6).min().fillna(0).values > 0
        res[name] = dict(events=int(len(ev)), events_test=int((g.index[ev] >= "2018-11-01").sum()))
        for hrs in (1, 3, 6):
            m = te & quiet[idx]; t = (w[idx] <= 6 * hrs)[m]
            S = {"Low wind speed": [-g.V.values[idx]], "Output below curve now": [-mon._z(g)[idx]],
                 "Network probability": [Z[f"CNN-LSTM-Att|{s}"] for s in range(5)], "AEWI (attention entropy)": [], "Gradient boosting": [Z[f"Gradient boosting|{s}"] for s in range(5)]}
            for s in range(5):
                a = Z[f"att|{s}"]; S["AEWI (attention entropy)"].append(-(-(a * np.log2(a + 1e-10)).sum(1) / np.log2(a.shape[1]) * 100))
            for k, L in S.items():
                for s, q in enumerate(L): rows.append(dict(event=name, horizon=hrs, score=k, seed=s, auc=roc_auc_score(t, q[m]), n=int(m.sum()), pos=int(t.sum())))
        # TTE formula from the thesis: slope over the past 6 h, critical level 50
        base = np.median(w[idx][tr & quiet[idx] & (w[idx] <= 144)]) / 6
        for s in range(5):
            a = Z[f"att|{s}"]; A = pd.Series(-(a * np.log2(a + 1e-10)).sum(1) / np.log2(a.shape[1]) * 100, idx).reindex(range(n)).values
            if name == "20% rule event": res[f"AEWI seed {s}"] = dict(median=float(np.nanmedian(A)), p1=float(np.nanquantile(A, .01)), min=float(np.nanmin(A)), below80=float(np.nanmean(A[np.isfinite(A)] < 80)))
            c = np.arange(36) - 17.5; M = np.lib.stride_tricks.sliding_window_view(A, 36); sl = np.full(n, np.nan); sl[35:] = (M * c).sum(1) / (c**2).sum()
            m = (te & quiet[idx] & (w[idx] <= 144)); i = idx[m]; T = np.where(sl[i] < 0, np.maximum(0, A[i] - 50) / np.maximum(-sl[i], 1e-9) / 6, np.inf); real = w[i] / 6
            f = np.isfinite(sl[i]); fin = f & np.isfinite(T)
            tte.append(dict(event=name, seed=s, n=int(f.sum()), no_estimate=float(1 - fin.sum() / f.sum()), mae=float(np.abs(np.minimum(T[fin], 24) - real[fin]).mean()),
                            mae_constant=float(np.abs(base - real[fin]).mean()), corr=float(pd.Series(np.minimum(T[fin], 24)).corr(pd.Series(real[fin]), method="spearman"))))
    W, Y = D["W"].reshape(len(D["W"]), -1), D["Y"]; r = np.random.default_rng(0); p = r.permutation(len(Y)); k = int(te.sum()); a, b = p[k:], p[:k]
    m = GB(random_state=0, max_iter=300, learning_rate=.05).fit(W[a], Y[a]); h = m.predict(W[b]); res["random split"] = dict(acc=accuracy_score(Y[b], h), f1=f1_score(Y[b], h))
    m = GB(random_state=0, max_iter=300, learning_rate=.05).fit(W[~te], Y[~te]); h = m.predict(W[te]); res["chronological split"] = dict(acc=accuracy_score(Y[te], h), f1=f1_score(Y[te], h))
    X1 = W[:, -4:]; now = D["now"]; m = GB(random_state=0, max_iter=300).fit(X1[~te], now[~te]); h = m.predict(X1[te]); res["current row only, current label"] = dict(acc=accuracy_score(now[te], h), f1=f1_score(now[te], h))
    os.makedirs(out, exist_ok=True); pd.DataFrame(rows).to_csv(f"{out}/e3_auc.csv", index=False); pd.DataFrame(tte).to_csv(f"{out}/e3_tte.csv", index=False); json.dump(res, open(f"{out}/e3_misc.json", "w"), indent=1, default=float)
if __name__ == "__main__": main(*sys.argv[1:4])
