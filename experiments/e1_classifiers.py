"""E1: next-step anomaly classification (the thesis task) with trivial baselines, chronological split, 5 seeds."""
import sys, json, time, numpy as np, pandas as pd, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from windguard.data import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, average_precision_score, accuracy_score

def prepare(path, L=24):
    g = to_grid(load(path)); X = features(g); y = deviation_label(g).values
    idx = windows(X, L); idx = idx[(idx + 1 < len(y))]; idx = idx[np.isfinite(y[idx + 1])]
    t = g.index[idx + 1]
    tr = t < "2018-09-01"; te = t >= "2018-11-01"; va = ~tr & ~te
    mu, sd = np.nanmean(X[g.index < "2018-09-01"], 0), np.nanstd(X[g.index < "2018-09-01"], 0)
    Xn = (X - mu) / sd
    return dict(g=g, y=y, idx=idx, tr=tr, va=va, te=te, Xn=Xn, W=stack(Xn, idx, L), Y=y[idx + 1], now=y[idx])

def score(y, p, thr):
    h = p >= thr
    return dict(acc=accuracy_score(y, h), prec=precision_score(y, h, zero_division=0), rec=recall_score(y, h), f1=f1_score(y, h),
                auc=roc_auc_score(y, p), ap=average_precision_score(y, p), fpr=float(h[y == 0].mean()))

def best_thr(y, p):
    q = np.unique(np.quantile(p, np.linspace(.02, .98, 97)))
    return q[np.argmax([f1_score(y, p >= a) for a in q])]

def main(path, out, seeds=5):
    import tensorflow as tf; from windguard.nets import build
    os.makedirs(out, exist_ok=True)
    D = prepare(path); W, Y, tr, va, te = D["W"], D["Y"], D["tr"], D["va"], D["te"]
    print("windows", len(Y), "train/val/test", tr.sum(), va.sum(), te.sum(), "rates", Y[tr].mean(), Y[va].mean(), Y[te].mean(), flush=True)
    R = []; P = {"Y": Y, "now": D["now"], "tr": tr, "va": va, "te": te, "idx": D["idx"]}
    def add(name, seed, p, sec):
        th = .5 if name in ("Always normal", "Persistence") else best_thr(Y[va], p[va])
        R.append(dict(model=name, seed=seed, sec=sec, **score(Y[te], p[te], th))); print(R[-1], flush=True); P[f"{name}|{seed}"] = p.astype("float32")
    add("Always normal", 0, np.zeros(len(Y)), 0); add("Persistence", 0, D["now"].astype(float), 0)
    flat = W.reshape(len(W), -1)
    t0 = time.time(); m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(flat[tr], Y[tr]); add("Logistic regression", 0, m.predict_proba(flat)[:, 1], time.time() - t0)
    for s in range(seeds):
        t0 = time.time(); m = HistGradientBoostingClassifier(random_state=s, early_stopping=True, max_iter=300, learning_rate=.05).fit(flat[tr], Y[tr]); add("Gradient boosting", s, m.predict_proba(flat)[:, 1], time.time() - t0)
    for kind in ("ANN", "CNN", "LSTM", "CNN-LSTM", "CNN-LSTM-Att"):
        for s in range(seeds):
            t0 = time.time(); net, att = build(kind, seed=s)
            net.fit(W[tr], Y[tr], validation_data=(W[va], Y[va]), epochs=40, batch_size=256, verbose=0,
                    callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=.5)])
            add(kind, s, net.predict(W, batch_size=2048, verbose=0)[:, 0], time.time() - t0)
            if att is not None:
                P[f"att|{s}"] = att.predict(W, batch_size=2048, verbose=0).astype("float32"); net.save_weights(f"{out}/hybrid_{s}.weights.h5")
            pd.DataFrame(R).to_csv(f"{out}/e1_runs.csv", index=False); np.savez_compressed(f"{out}/e1_preds.npz", **P)
    print("done", flush=True)
if __name__ == "__main__": main(*sys.argv[1:3])
