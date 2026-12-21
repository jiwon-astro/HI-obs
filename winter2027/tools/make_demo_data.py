"""(조교용) 노트북 연습용 데모 데이터를 만든다.  학생은 실행할 필요 없음.

1) demo_data/camp2025_inner/   : 2025 SNU 자연과학캠프 혼 관측 (2025-08-04, 서울대, l = 14°-89°, b ≈ 0°)
   같은 지향의 프레임을 중앙값으로 합친 파워 스펙트럼 + 관측 기록(log_2025-08-04.csv)
2) demo_data/radiolab2026_calibrated/ : KAIST RadioLab 2026년 5월 반은하중심 관측 (20° 혼, l = 142°-221°)
   이미 보정된 T_A(v_LSR) 124개 (MW_HI_kinematics.ipynb 결과)
    python make_demo_data.py
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.table import Table

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import ttrt  # noqa: E402

CAMP = Path("D:/Programing/Astronomy/2025NatCamp/snu_astro_camp_2025/demo_data")
RADIOLAB = Path("D:/Programing/Astronomy/Internship_ugrlab/output/MW_HI_kinematics/reduced_spectra.npz")
SNU = (37.459, 126.952)          # 서울대 관측 위치 (대략)


def camp():
    out = HERE / "demo_data" / "camp2025_inner"
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for f in sorted(CAMP.glob("*.csv")):
        m = re.match(r"(\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d)_(-?\d+)_(-?\d+)_(sky|ground)_\d+\.csv", f.name)
        if m:
            groups[m.groups()].append(f)
    rows = []
    for (t, x, y, kind), files in groups.items():
        freq, power = ttrt.read_power(files)
        typ = "sky" if kind == "sky" else "gnd"
        name = f"{t}_{x}_{y}_{typ}.csv"
        Table({"frequency": freq, "power": power}).write(out / name, format="csv", delimiter="\t", overwrite=True)
        ut = t[:10] + "T" + t[11:].replace("-", ":")
        # sky: (x, y) = (l, b);  ground: (x, y) = (az, alt) of the absorber direction
        l, b = (float(x), float(y)) if typ == "sky" else (np.nan, np.nan)
        rows.append(dict(UT=ut, type=typ, **{"obs_lat [deg]": SNU[0], "obs_lon [deg]": SNU[1]},
                         **{"l [deg]": l, "b [deg]": b, "n_frames": len(files), "filename": name}))
    log = Table(rows=rows)
    log.sort("UT")
    log.write(out / "log_2025-08-04.csv", format="csv", delimiter="\t", overwrite=True)
    print(f"camp2025_inner: {len(log)} spectra ({(log['type'] == 'sky').sum()} sky)")


def radiolab():
    out = HERE / "demo_data" / "radiolab2026_calibrated"
    d = np.load(RADIOLAB)
    for k in range(len(d["l"])):
        name = Path(str(d["fname"][k])).stem
        meta = dict(time_ut=name[:11] + name[11:19].replace("-", ":"), l=float(d["l"][k]), b=float(d["b"][k]),
                    T_sys=float(d["Tsys"][k]), telescope="KAIST RadioLab horn (FWHM 20 deg)")
        ok = np.isfinite(d["T"][k])
        ttrt.save_calibrated(out, name, meta, d["V"][ok], d["T"][k][ok])
    print(f"radiolab2026_calibrated: {len(d['l'])} spectra")


if __name__ == "__main__":
    camp()
    radiolab()
