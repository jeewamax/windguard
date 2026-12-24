"""Draw the paper's four figures from the saved results. Usage: figures.py T1.csv RESULTS_DIR OUT_DIR"""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from windguard.data import *
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
B, R, G = "#0b5f8f", "#c4161c", "#8a979e"
def main(path, res, out):
    os.makedirs(out, exist_ok=True); g = to_grid(load(path)); y = deviation_label(g)
    f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained"); m = y == 0; a.scatter(g.V[m], g.P[m], s=1, c=G, alpha=.25, lw=0, rasterized=True); m = y == 1; a.scatter(g.V[m], g.P[m], s=1, c=R, alpha=.4, lw=0, rasterized=True)
    c = g.dropna().sort_values("V"); a.plot(c.V, c.Pt, c="k", lw=1); a.set(xlabel="Wind speed (m/s)", ylabel="Active power (kW)", xlim=(-.5, 26), ylim=(-100, 3850)); a.annotate("Manufacturer curve", (14, 3600), (14.5, 2900), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6)); a.text(14.5, 1500, "Flagged by\n20% rule", color=R, fontsize=8)
    ed = [3, 4, 5, 6, 7, 8, 10, 12, 26]; k = pd.cut(g.V, ed); sh = 100 * y.groupby(k, observed=True).sum() / y.sum(); L = np.maximum(g.Pt - g.P, 0).where(y == 1); el = 100 * L.groupby(k, observed=True).sum() / L.sum(); x = np.arange(len(sh))
    b.bar(x - .2, sh, .4, color=R); b.bar(x + .2, el, .4, color=B, hatch="///", edgecolor="w", lw=0); b.set_xticks(x, ["3–4", "4–5", "5–6", "6–7", "7–8", "8–10", "10–12", ">12"], rotation=35); b.set(xlabel="Wind speed (m/s)", ylabel="Share of total (%)"); b.legend(["Flagged records", "Lost energy in flagged records"], loc="upper right"); b.set_ylim(0, max(sh.max(), el.max()) * 1.3)
    for z, t in ((a, "a"), (b, "b")): z.set_title(t, loc="left", fontweight="bold", x=-.12)
    f.savefig(f"{out}/fig1.png"); plt.close(f); pd.DataFrame({"flagged%": sh, "energy%": el}).round(1).to_csv(f"{out}/fig1.csv")
    r = pd.read_csv(f"{res}/e1/e1_runs.csv"); o = ["Always normal", "Logistic regression", "ANN", "CNN", "LSTM", "CNN-LSTM", "CNN-LSTM-Att", "Gradient boosting", "Persistence"]; f, ax = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True, layout="constrained")
    for z, c, t in ((ax[0], "f1", "F1-score"), (ax[1], "acc", "Accuracy")):
        for i, n in enumerate(o):
            v = r[r.model == n][c].values; col = R if n == "Persistence" else B; z.plot(v, i + np.linspace(-.18, .18, len(v)) if len(v) > 1 else [i], "o", ms=3, c=col, alpha=.55); z.plot([v.mean()] * 2, [i - .3, i + .3], c=col, lw=2)
        z.axvline(r[r.model == "Persistence"][c].iloc[0], c=R, lw=.8, ls="--"); z.set_xlabel(t + " on the test period")
    ax[0].set_yticks(range(len(o)), ["CNN-LSTM-attention" if n == "CNN-LSTM-Att" else n + (" (no model)" if n in ("Persistence", "Always normal") else "") for n in o]); f.savefig(f"{out}/fig2.png"); plt.close(f)
    d = pd.read_csv(f"{res}/e3/e3_auc.csv"); d = d[d.horizon == 3]; S = ["Low wind speed", "Output below curve now", "Gradient boosting", "Network probability", "AEWI (attention entropy)"]; f, ax = plt.subplots(1, 2, figsize=(6.5, 2.2), sharey=True, layout="constrained")
    for z, e, t in ((ax[0], "20% rule event", "20% rule event in the next 3 h"), (ax[1], "Turbine stop", "Turbine stop in the next 3 h")):
        for i, s in enumerate(S[::-1]):
            v = d[(d.event == e) & (d.score == s)].auc.values; col = R if s.startswith("AEWI") else B; z.plot(v, [i] * len(v), "o", ms=4, c=col, alpha=.55); z.plot([v.mean()] * 2, [i - .3, i + .3], c=col, lw=2)
        z.axvline(.5, c="k", lw=.8, ls="--"); z.set(xlabel="AUROC (0.5 = chance)", title=t, xlim=(.08, 1))
    ax[0].set_yticks(range(5), [s if not s.startswith("AEWI") else "Attention entropy (AEWI)" for s in S[::-1]]); f.savefig(f"{out}/fig3.png"); plt.close(f)
    r = pd.read_csv(f"{res}/e2/e2_runs.csv"); r["det"] = r.detector.str.replace(r" seed \d", "", regex=True); D = ["20% rule (thesis)", "WindGuard, no direction", "WindGuard", "Gradient-boosting curve"]; F = ["None (healthy)", "Power loss 3%", "Power loss 5%", "Power loss 10%", "Power loss 20%", "Slow loss to 10% in 14 d", "Wind sensor reads 5% high"]
    M = 100 * r[r.det.isin(D)].groupby(["fault", "det"]).day.apply(lambda x: x.notna().mean()).unstack("det").loc[F, D]; f, z = plt.subplots(figsize=(6.5, 3), layout="constrained"); im = z.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(7):
        for j in range(4): z.text(j, i, f"{M.iloc[i, j]:.0f}", ha="center", va="center", color="w" if M.iloc[i, j] > 60 else "k", fontsize=9)
    z.axhline(.5, c="k", lw=1); z.set_xticks(range(4), ["20% rule", "WindGuard,\nno direction", "WindGuard", "Gradient-boosting\ncurve"]); z.set_yticks(range(7), ["No fault (false alarms)"] + F[1:]); z.xaxis.tick_top(); z.tick_params(length=0); [s.set_visible(False) for s in z.spines.values()]; f.colorbar(im, label="Runs with an alarm in 21 days (%)", shrink=.9); f.savefig(f"{out}/fig4.png"); plt.close(f); M.round(1).to_csv(f"{out}/fig4.csv")
if __name__ == "__main__": main(*sys.argv[1:4])
