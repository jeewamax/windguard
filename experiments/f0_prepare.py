"""Hourly tables from the raw Fuhrlander files (converted to pickles of 10-minute means)."""
import sys, pandas as pd, numpy as np
C = {"MainBrg1": "wtrm_avg_TrmTmp_Brg1", "MainBrg2": "wtrm_avg_TrmTmp_Brg2", "GbxOil": "wtrm_avg_TrmTmp_GbxOil", "GbxSump": "wtrm_avg_TrmTmp_Gbx", "GbxB150": "wtrm_avg_TrmTmp_GbxBrg450", "GbxB151": "wtrm_avg_TrmTmp_GbxBrg151", "GbxB152": "wtrm_avg_TrmTmp_GbxBrg152", "GbxB451": "wtrm_avg_TrmTmp_GbxBrg451", "GbxB452": "wtrm_avg_TrmTmp_GbxBrg452",
     "GbxWater": "wtrm_avg_TrmTmp_GbxClWtBkw", "GenWater": "wtrm_avg_TrmTmp_GnClWtBkw", "GenBrgDE": "wtrm_avg_TrmTmp_GnBrgDE", "GenBrgNDE": "wtrm_avg_TrmTmp_GnBrgNDE", "GenWinding": "wgen_avg_GnTmp_phsA", "Transformer": "wgdc_avg_LoVTmp", "Nacelle": "wnac_avg_NacTmp"}
def main(src, out):
    Q = pd.read_pickle(src); R = {}
    for k, q in Q.items():
        d = pd.DataFrame({"P": q["wgdc_avg_TriGri_PwrAt"], "Ta": q["wnac_avg_ExlTmp"].where(q["wnac_avg_ExlTmp"].between(-30, 50)), "V1": q["wnac_avg_WSpd1"], "V2": q["wnac_avg_WSpd2"]}); a, b = d.V1.where(d.V1 > .1), d.V2.where(d.V2 > .1)
        d.insert(1, "V", b.where(b.notna(), a)); d = d.drop(columns=["V1", "V2"])
        for n, c in C.items(): d[n] = q[c]
        h = d.resample("1h").mean(); h = h.where(d.P.resample("1h").count() >= 4); R[k] = h
    pd.to_pickle(R, out)
if __name__ == "__main__": main(*sys.argv[1:3])
