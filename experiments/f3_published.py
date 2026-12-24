"""Section 3.3 of the fleet paper: the mix-up seen by a published neighbour method, and the healthy period of turbine 81.
Usage: f3_published.py TABLES_DIR RESULTS_DIR   (TABLES_DIR has Q10.pkl; RESULTS_DIR has fig_data.pkl from f2_run.py)
The first part repeats only the main step of Marti-Puig et al. (2022): difference from the median of the five turbines, smoothed over 50 samples of 5 minutes."""
import sys, pickle, pandas as pd
P = "wgdc_avg_TriGri_PwrAt"
def main(src, res):
    Q = pd.read_pickle(f"{src}/Q10.pkl"); D = pickle.load(open(f"{res}/fig_data.pkl", "rb"))
    for name, s in (("gearbox temperature, C", "wtrm_avg_TrmTmp_Gbx"), ("gearbox oil pressure, bar", "wtrm_avg_Gbx_OilPres")):
        X = pd.DataFrame({k: Q[k][s] for k in Q}); m = (X[84] - X.median(axis=1)).rolling(25, min_periods=5).mean()[Q[84][P] > 100]
        n, w, b = m["2012-04-03":"2014-05-29 16:00"], m["2014-05-30":"2014-06-06 14:00"], m["2014-04-27":"2014-05-29 16:00"]; lo, hi = n.quantile([.01, .99]); out = lambda x: float(((x < lo) | (x > hi)).mean())
        print(f"{name}: normal 98% range {lo:.2f} to {hi:.2f}; 30 May to 6 June median {w.median():.2f}, outside {out(w):.1%}; 33 days before outside {out(b):.1%}")
    p = Q[81]["wtrm_avg_Gbx_OilPres"][Q[81][P] > 500]
    for a, b in (("2012-01-01", "2012-01-31"), ("2012-02-15", "2012-04-30")): print(f"turbine 81, {a} to {b}: {D['level'][81][a:b].median():.2f} C against neighbours, oil pressure {p[a:b].median():.2f} bar")
    r = Q[84][P].dropna(); print("first 25% of the records of turbine 84 end on", r.index[int(.25 * len(r))])
if __name__ == "__main__": main(*sys.argv[1:3])
