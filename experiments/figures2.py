"""Figures of the fleet paper. Usage: figures2.py fig_data.pkl OUT_DIR"""
import sys, os, pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as md
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
B, R, G = "#0b5f8f", "#c4161c", "#8a979e"
def main(p, out):
    D = pickle.load(open(p, "rb")); os.makedirs(out, exist_ok=True); T = pd.Timestamp
    f, ax = plt.subplots(2, 1, figsize=(6.5, 4.4), sharex=True, layout="constrained"); r = D["raw84"]
    for c, n, s, col in (("GbxSump", "Gearbox sump", "-", R), ("GbxB150", "Gearbox bearing 150", "-", B), ("Nacelle", "Nacelle air", "--", "k")): ax[0].plot(r.index, r[c], s, lw=1, c=col, label=n)
    ax[0].set(ylabel="Recorded value (°C)", ylim=(0, 125)); ax[0].legend(ncol=3, loc="upper left"); n = D["naive84"]; ax[1].plot(n.index, n, "o-", ms=4, c=B, lw=1); ax[1].set(ylabel="Largest gearbox residual (°C)", ylim=(0, 32)); ax[1].annotate("Channels mixed\nafter a power loss", (T("2014-05-30"), 16.9), (T("2014-05-23 12:00"), 21), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6))
    for a in ax: a.axvspan(T("2014-05-29 16:50"), T("2014-06-06 14:10"), color=R, alpha=.1, lw=0); a.axvline(T("2014-06-06 14:10"), c="k", lw=1)
    ax[1].text(T("2014-06-06 17:00"), 28, "Turbine stops\nfor 118 days", fontsize=8, va="top"); ax[1].xaxis.set_major_formatter(md.DateFormatter("%d %b")); ax[1].set_xlim(T("2014-05-18"), T("2014-06-09")); ax[0].set_title("a", loc="left", fontweight="bold", x=-.08); ax[1].set_title("b", loc="left", fontweight="bold", x=-.08); f.savefig(f"{out}/figA.png"); plt.close(f)
    f, a = plt.subplots(figsize=(6.5, 2.6), layout="constrained")
    for i, k in enumerate((80, 81, 82, 83, 84)):
        s = D["share"][k]; m = s.index.isin(D["bad"][k]); j = (i - 2) * 0; a.scatter(s.index[~m], np.full((~m).sum(), 4 - i) + .75 * s.values[~m], s=3, c=G, lw=0); a.scatter(s.index[m], np.full(m.sum(), 4 - i) + .75 * s.values[m], s=9, c=R, lw=0, marker="s"); a.axhline(4 - i, c=G, lw=.5)
    a.set_yticks(range(5), [f"Turbine {k}" for k in (84, 83, 82, 81, 80)]); a.set_ylim(-.15, 5); a.annotate("22 Mar–1 Apr 2012", (T("2012-04-02"), .6), (T("2012-06-10"), .72), fontsize=8, color=R, va="center", arrowprops=dict(arrowstyle="-", lw=.6, color=R)); a.annotate("30 May–6 Jun 2014", (T("2014-05-29"), .65), (T("2013-09-20"), .72), fontsize=8, color=R, va="center", ha="center", arrowprops=dict(arrowstyle="-", lw=.6, color=R)); f.savefig(f"{out}/figB.png"); plt.close(f)
    f, ax = plt.subplots(3, 1, figsize=(6.5, 4.6), sharex=True, layout="constrained", height_ratios=[3, 2, .7]); L = D["level"]
    for k in (80, 82, 83, 84): ax[0].plot(L[k].index, L[k], c=G, lw=.8)
    ax[0].plot(L[81].index, L[81], c=R, lw=1.6); ax[0].text(T("2012-08-25"), 5.6, "Turbine 81", color=R, fontsize=8); ax[0].text(T("2012-08-25"), -2.6, "Other turbines", color="#5b666c", fontsize=8); ax[0].set(ylabel="Gearbox against\nneighbours (°C)", ylim=(-4, 10)); P = D["press"]
    for k in (80, 82, 83): ax[1].plot(P[k].index, P[k], c=G, lw=.8)
    ax[1].plot(P[81].index, P[81], c=R, lw=1.6); ax[1].set(ylabel="Gearbox oil\npressure (bar)", ylim=(1, 2.5)); ax[2].vlines(D["al81"], 0, 1, color=R, lw=.8); ax[2].set(yticks=[], ylim=(0, 1)); ax[2].set_ylabel("Alarm\ndays", rotation=0, ha="right", va="center"); ax[2].spines["left"].set_visible(False)
    for a in ax: a.axvline(T("2014-08-08"), c="k", lw=1, ls="--")
    ax[0].text(T("2014-08-18"), 9.6, "Service\n8 Aug 2014", fontsize=8, va="top"); f.savefig(f"{out}/figC.png"); plt.close(f)
    f, a = plt.subplots(figsize=(4.6, 2.7), layout="constrained"); W = 100 * D["perf"]; x = np.arange(4)
    for (m, r_), c, h, o in zip(W.iterrows(), ("#c9d3d8", "#7fb0cc", B), ("", "///", ""), (-.27, 0, .27)): a.bar(x + o, r_, .26, color=c, hatch=h, edgecolor="w", lw=0, label={"Own curve": "Own power curve", "+ air density": "With air density", "+ neighbours": "With air density and neighbours"}[m]); [a.text(i + o, v + 1.5, f"{v:.0f}", ha="center", fontsize=8) for i, v in enumerate(r_)]
    a.set_xticks(x, ["No loss\n(false alarms)", "3% loss", "5% loss", "10% loss"]); a.set(ylabel="Runs with an alarm (%)", ylim=(0, 112)); f.legend(loc="outside upper center", ncols=2); f.savefig(f"{out}/figD.png"); plt.close(f)
if __name__ == "__main__": main(*sys.argv[1:3])
