"""The time and join rules of the Hill of Towie reader, on a small MADE-UP zip in the published column layout."""
import os, sys, zipfile, numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from windguard.hill_of_towie import convert

def make(path, temps=True):
    t = pd.date_range("2026-01-01 00:10", periods=12, freq="10min"); base = pd.concat([pd.DataFrame({"TimeStamp": t, "StationId": s}) for s in (2304510, 2304511)])
    k = np.tile(np.arange(12.), 2)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("tblSCTurGrid_2026_01.csv", base.assign(wtc_ActPower_mean=k).to_csv(index=False)); z.writestr("tblSCTurbine_2026_01.csv", base.assign(wtc_AcWindSp_mean=8.).to_csv(index=False))
        if temps: z.writestr("tblSCTurTemp_2026_01.csv", base.assign(wtc_AmbieTmp_mean=5., wtc_Example_mean=50.).to_csv(index=False))

def test_hours_and_names(tmp_path):
    make(tmp_path / "2026.zip"); made = convert([str(tmp_path / "2026.zip")], str(tmp_path / "o")); assert [os.path.basename(p) for p, _ in made] == ["T01.csv", "T02.csv"]
    d = pd.read_csv(made[0][0]); assert list(d.time) == ["2026-01-01 00:00", "2026-01-01 01:00"]; assert list(d.power_kW) == [2.5, 8.5]; assert list(d.columns) == ["time", "power_kW", "wind_speed", "outside_temp", "Example_tmp"]

def test_missing_table(tmp_path):
    make(tmp_path / "2026.zip", temps=False)
    with pytest.raises(SystemExit, match="tblSCTurTemp"): convert([str(tmp_path / "2026.zip")], str(tmp_path / "o"))
