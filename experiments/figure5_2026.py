"""Figure 5 of the fleet paper. Usage: figure5_2026.py RESULTS_DIR OUT.png  (after g1_denmark_2026.py)"""
import sys, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
def main(d, out):
    g, al = pd.read_csv(f"{d}/g_month.csv"), pd.read_csv(f"{d}/g_alarm.csv"); al = al[al.rule.str.startswith("10%")].set_index("method"); f, ax = plt.subplots(1, 2, figsize=(6.4, 2.75), layout="constrained")
    for c, col, mk, ls in (("Neighbours", "#0b5f8f", "o", "-"), ("Own past", "#6B6B6B", "s", "--")):
        ax[0].plot(range(9), g[c], marker=mk, ls=ls, c=col, ms=4, label=c); ax[1].plot([10, 20, 30, 50], 100 * al.loc[c, ["found_10", "found_20", "found_30", "found_50"]].astype(float), marker=mk, ls=ls, c=col, ms=4)
    ax[0].set_xticks(range(9), "Jan Feb Mar Apr May Jun Jul Aug Sep".split()); ax[0].set(ylim=(0, 44), ylabel="Median monthly error (%)", xlabel="Month of 2026")
    ax[1].set_xticks([10, 20, 30, 50]); ax[1].set(ylim=(0, 106), xlim=(7, 53), ylabel="Turbines found (%)", xlabel="Loss added from April 2026 (%)")
    for a, l in zip(ax, "ab"): a.set_title(l, loc="left", fontweight="bold", x=-.14)
    f.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=2); f.savefig(out); plt.close(f)
if __name__ == "__main__": main(*sys.argv[1:3])
