"""(조교용) 학생 노트북 00-05를 만든다:  python build_notebooks.py   (winter2027/ 에 .ipynb 생성)"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}

SETUP = r'''
import numpy as np
import matplotlib.pyplot as plt
import ttrt

plt.rcParams.update({"font.size": 13, "axes.unicode_minus": False, "mathtext.fontset": "stix",
                     "legend.frameon": False, "figure.dpi": 110})
for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans KR"):     # 한글 글꼴 (있는 것 사용)
    if any(f == x.name for x in __import__("matplotlib").font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
'''


def nb(cells, name):
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = KERNEL
    book.cells = [nbf.v4.new_markdown_cell(c[3:].strip("\n")) if c.startswith("md:")
                  else nbf.v4.new_code_cell(c.strip("\n")) for c in cells]
    nbf.write(book, ROOT / name)
    print("wrote", name)


# ============================================================================ 00
nb([
"""md:
# 00. 설치 확인

관측 전에 한 번 실행해서 모든 셀이 오류 없이 끝나는지 확인한다. 설치 방법은 `SETUP.md`를 보자.
""",
"""
import sys, numpy, scipy, matplotlib, astropy
print("Python    ", sys.version.split()[0])
for m in (numpy, scipy, matplotlib, astropy):
    print(f"{m.__name__:10s}", m.__version__)
""",
SETUP,
"""md:
## 서베이 모형 불러오기
`ttrt.reference_spectrum(l, b, fwhm)` 은 LAB 서베이(Kalberla et al. 2005)를 지름 `fwhm`의 빔으로 본 스펙트럼을 준다.
`fwhm=0` 이면 서베이 원본(빔 36′)이다. 아래 그림이 나오면 설치가 끝난 것이다.
""",
"""
fig, ax = plt.subplots(figsize=(8, 3.5))
for fw, c in ((0, "0.6"), (40, "C3")):
    v, T = ttrt.reference_spectrum(30, 0, fwhm=fw)
    ax.plot(v, T, c=c, label="LAB 원본" if fw == 0 else f"{fw}° 빔")
ax.set(xlabel=r"$v_{\\rm LSR}$ [km/s]", ylabel=r"$T_b$ [K]", title=r"$\\ell$ = 30°, $b$ = 0°")
ax.legend(); plt.show()
""",
"""md:
## SDR 연결 확인 (관측용 컴퓨터만)
TTRT의 SDR을 USB에 꽂고 `CHECK_SDR = True` 로 바꿔 실행한다. 드라이버 설치는 `SETUP.md` 3절.
""",
"""
CHECK_SDR = False
if CHECK_SDR:
    from rtlsdr import RtlSdr
    try:
        sdr = RtlSdr(); print("SDR 연결됨:", sdr.get_tuner_type()); sdr.close()
    except Exception as e:
        print("SDR을 찾지 못함:", e)
""",
], "00_setup_check.ipynb")

# ============================================================================ 01
nb([
"""md:
# 01. 관측

**순서** (한 지향에 2–3분)

1. 관측할 은하좌표 (ℓ, b)를 정하고, 아래 표로 **고도와 나침반 방위각**을 구한다.
2. 혼 입구를 흡수체(또는 땅)로 향하게 하고 **ambient 프레임**을 찍는다 (`gnd`). 온도계로 기온도 적는다.
3. 혼을 목표 방향으로 돌리고 **하늘 프레임**을 찍는다 (`sky`). 입력하는 방위각은 **진북 기준**이다.
4. 관측 기록(`data/log/log_날짜.csv`)에 한 줄이 생겼는지 확인한다. 이상한 일(태양, 사람, 바람)은 따로 적는다.

**주의**

- 고도 30° 아래는 땅의 열복사가 빔에 들어온다. 30° 이상만 쓰자.
- 점심에는 태양이 (ℓ, b) ≈ (14°, −13°)에 있다. 태양에서 30° 안쪽은 연속파가 수–수십 K 더해진다.
- 고흥의 자기 편각은 약 −8.6°이다. 나침반이 가리키는 북쪽은 진북보다 8.6° 서쪽이다 (`ttrt.compass_to_true`).
""",
SETUP,
"""md:
## 1. 지금 무엇을 볼 수 있나
`TARGETS` 를 바꾸고 실행하면 지금(또는 `WHEN`) 각 목표의 고도, 방위각, 태양과의 거리를 보여 준다.
""",
"""
from astropy.time import Time
import astropy.units as u

WHEN = Time.now()                      # 예: Time("2027-01-06T12:20:00") - 9*u.hour  (KST -> UTC)
TARGETS = [(l, 0) for l in range(20, 181, 10)]

print(f"UTC {WHEN.isot[:16]}   (KST {(WHEN + 9*u.hour).isot[11:16]})")
print("   l    b |  고도   방위(진북)  나침반 | 태양과의 각")
for l, b in TARGETS:
    alt, az, az_mag = ttrt.target_altaz(l, b, WHEN)
    sep = ttrt.sun_separation(l, b, WHEN)
    flag = "" if alt >= 30 else "  <- 고도 낮음"
    flag += "  <- 태양 가까움" if (sep < 30 and alt > 0) else ""
    print(f"{l:4.0f} {b:4.0f} | {alt:5.1f}  {az:8.1f}  {az_mag:7.1f} | {sep:6.1f}{flag}")
""",
"""md:
## 2. 데이터 받기
`radio` 패키지(HI-obs)의 `Exposure` 를 쓴다. 조마다 폴더를 따로 두자 (`GROUP`).
`Exposure.run()` 은 고도와 방위각(진북 기준)을 물어본다. `n_obs` 프레임 하나가 약 0.1초이고,
`n_obs=300` 이면 약 30초 적분이다.
""",
"""
from pathlib import Path
from radio import set_root_dir
from radio.sdr import Exposure

GROUP = "group1"
set_root_dir(Path.cwd() / "observations" / GROUP)     # data/ 와 data/log/ 가 여기에 생긴다
RUN_SDR = False                                         # 관측할 때 True

if RUN_SDR:
    gnd = Exposure(n_obs=300, exposure_type="gnd")       # ambient (흡수체/땅)
    gnd.run()
""",
"""
if RUN_SDR:
    sky = Exposure(n_obs=300, exposure_type="sky")       # 고도, 방위각(진북)을 입력
    sky.run()
""",
"""md:
## 3. 방금 받은 스펙트럼 빠르게 보기
""",
"""
if RUN_SDR:
    log = ttrt.read_log(Path.cwd() / "observations" / GROUP / "data" / "log")
    data_dir = Path.cwd() / "observations" / GROUP / "data"
    last_sky = log[log["type"] == "sky"][-1]; last_gnd = log[log["type"] == "gnd"][-1]
    f, Ps = ttrt.read_power(data_dir / last_sky["filename"])
    f, Pa = ttrt.read_power(data_dir / last_gnd["filename"])
    cal = ttrt.yfactor(f, Ps, Pa, T_amb=280.0)
    print(f"Y = {cal['Y']:.3f},  T_sys = {cal['T_sys']:.0f} K")
    plt.plot(ttrt.velocity(f), cal["T_A"]); plt.xlabel("v [km/s] (LSR 보정 전)"); plt.ylabel("T_A [K]"); plt.show()
""",
], "01_observation.ipynb")

# ============================================================================ 02
nb([
"""md:
# 02. 보정: 파워 → 안테나 온도 → LSR 속도

이 노트북 하나로 관측한 모든 하늘 스펙트럼을 같은 방법으로 보정해 `calibrated/` 에 저장한다.
03, 04 노트북은 저장된 결과만 읽는다.

연습용 데이터: `demo_data/camp2025_inner` (2025 서울대 자연과학캠프, 혼 안테나, ℓ = 14°–89°, b ≈ 0°).
직접 관측한 데이터로 바꾸려면 `DATA` 와 `LOCATION`, `T_AMB` 만 바꾸면 된다.

| 단계 | 식 | 가정 |
|---|---|---|
| ① 온도 눈금 (Y-factor) | $P = G(T + T_{\\rm sys})$, $Y = P_{\\rm amb}/P_{\\rm off}$, $T_{\\rm sys} = (T_{\\rm amb} - Y T_{\\rm sky})/(Y-1)$ | $G$, $T_{\\rm sys}$가 두 측정 사이에 같다 |
| ② 속도 | $v = c\\,(f_0 - f)/f_0$ | 도플러 효과 (전파 관례) |
| ③ LSR 보정 | $v_{\\rm LSR} = v + v_{\\rm 지구} + v_{\\odot}$ | 태양의 고유운동 (11.1, 12.24, 7.25) km/s |
| ④ 기저선 | 선이 없는 구간에 다항식을 맞춰 뺀다 | HI는 −160 ~ +170 km/s 안에만 있다 |
""",
SETUP,
"""
from pathlib import Path
from astropy.coordinates import EarthLocation
import astropy.units as u

DATA = Path("demo_data/camp2025_inner")                        # 내 데이터: Path("observations/group1/data")
LOG_DIR = DATA                                                  # 내 데이터: DATA / "log"
LOCATION = EarthLocation.from_geodetic(126.952 * u.deg, 37.459 * u.deg)   # 데모(서울대). 고흥: ttrt.GOHEUNG
T_AMB, T_SKY = 300.0, 10.0                                      # ambient 온도(기온) [K], 선 없는 하늘 [K]
OUT = Path("calibrated") / DATA.name

log = ttrt.read_log(LOG_DIR)
sky, gnd = log[log["type"] == "sky"], log[log["type"] == "gnd"]
print(f"하늘 {len(sky)}개, ambient {len(gnd)}개")
sky["UT", "l [deg]", "b [deg]", "filename"][:5]
""",
"""md:
## 1. 한 스펙트럼으로 단계별로 보기
ambient 프레임은 하늘 프레임과 **시간이 가장 가까운 것**을 쓴다 (수신기 이득이 시간에 따라 변하므로).
""",
"""
from astropy.time import Time

k = 8                                                           # 몇 번째 하늘 스펙트럼?
row = sky[k]
t_sky = Time(row["UT"])
g = gnd[np.argmin(np.abs((Time(gnd["UT"]) - t_sky).to_value(u.min)))]
freq, P_sky = ttrt.read_power(DATA / row["filename"])
freq, P_amb = ttrt.read_power(DATA / g["filename"])
print(f"하늘: l = {row['l [deg]']}, b = {row['b [deg]']}, {row['UT']}   ambient: {g['UT']}")

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(freq, 10 * np.log10(P_sky), label="하늘 $P_{sky}$")
ax.plot(freq, 10 * np.log10(P_amb), label="ambient $P_{amb}$")
ax.axvline(ttrt.F0, c="k", ls=":", lw=1)
ax.set(xlabel="주파수 [MHz]", ylabel="파워 [dB]"); ax.legend(); plt.show()
""",
"""md:
**① Y-factor.** 선이 없는 채널에서 $Y = P_{\\rm amb}/P_{\\rm off}$를 구하면 시스템 온도가 나온다.
그다음 채널마다 $G(f) = P_{\\rm amb}(f)/(T_{\\rm amb}+T_{\\rm sys})$로 나누면 수신기의 대역 모양도 함께 지워진다.
""",
"""
cal = ttrt.yfactor(freq, P_sky, P_amb, T_amb=T_AMB, T_sky=T_SKY)
print(f"Y = {cal['Y']:.3f}   T_sys = {cal['T_sys']:.0f} K")
plt.figure(figsize=(9, 3.5)); plt.plot(freq, cal["T_A"])
plt.xlabel("주파수 [MHz]"); plt.ylabel("$T_A$ [K]"); plt.show()
""",
"""md:
**② ③ 속도와 LSR 보정.** 지구는 태양 주위를 30 km/s로 돌고, 태양은 주변 별들의 평균(LSR)에 대해 20 km/s로 움직인다.
같은 방향이라도 날짜에 따라 속도가 최대 ±30 km/s 달라지므로 반드시 보정한다.
""",
"""
v_corr = ttrt.lsr_correction(row["l [deg]"], row["b [deg]"], row["UT"], location=LOCATION)
v = ttrt.velocity(freq) + v_corr
print(f"LSR 보정 = {v_corr:+.2f} km/s")
""",
"""md:
**④ 기저선.** 선이 없는 구간(−160 km/s 아래, +170 km/s 위)에 3차 다항식을 맞춰 뺀다.
남은 요동의 표준편차가 잡음이다. 이론값(방사계 방정식)은 $\\sigma = T_{\\rm sys}/\\sqrt{\\Delta\\nu\\,t}$.
""",
"""
T_line, base = ttrt.baseline(v, cal["T_A"])
sig = ttrt.noise(v, T_line)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].plot(v, cal["T_A"], lw=0.8); ax[0].plot(v, base, c="C3", label="기저선")
ax[0].axvspan(-160, 170, color="0.92"); ax[0].set(xlabel=r"$v_{\\rm LSR}$ [km/s]", ylabel="$T_A$ [K]"); ax[0].legend()
ax[1].plot(v, T_line, lw=0.6, c="0.6"); ax[1].plot(v, ttrt.smooth(T_line, 8), c="k", label="8채널 평균 (≈5 km/s)")
ax[1].axhline(0, c="0.5", lw=0.8)
ax[1].set(xlabel=r"$v_{\\rm LSR}$ [km/s]", ylabel="$T_A$ [K]", xlim=(-200, 250), title=f"잡음 σ = {sig:.2f} K / 채널")
ax[1].legend(); plt.show()
""",
"""md:
**서베이와 비교.** `ttrt.reference_spectrum` 으로 LAB 서베이를 우리 빔으로 본 스펙트럼을 만들 수 있다.
두 스펙트럼의 비 $T_A/T_b$가 **빔 효율 η**의 추정값이다. 모양이 안 맞으면 지향, 빔 크기, 보정 중 무엇이 틀렸는지 생각해 보자.
""",
"""
FWHM = 20.0                                       # 데모 혼의 빔 [deg]. TTRT는 05 노트북에서 잰 값
v_ref, T_ref = ttrt.reference_spectrum(row["l [deg]"], row["b [deg]"], fwhm=FWHM)
T_ref_on_v = np.interp(v, v_ref, T_ref)
m = np.abs(v) < 150
eta = np.sum(T_line[m] * T_ref_on_v[m]) / np.sum(T_ref_on_v[m] ** 2)
plt.figure(figsize=(9, 3.5))
plt.plot(v, ttrt.smooth(T_line, 8), c="k", label="관측 $T_A$")
plt.plot(v_ref, eta * T_ref, c="C3", label=f"LAB × {FWHM:.0f}° 빔 × η (η = {eta:.2f})")
plt.xlim(-150, 200); plt.xlabel(r"$v_{\\rm LSR}$ [km/s]"); plt.ylabel("[K]"); plt.legend(); plt.show()
""",
"""md:
## 2. 모든 하늘 스펙트럼 보정해서 저장
""",
"""
for row in sky:
    g = gnd[np.argmin(np.abs((Time(gnd["UT"]) - Time(row["UT"])).to_value(u.min)))]
    freq, P_sky = ttrt.read_power(DATA / row["filename"])
    freq, P_amb = ttrt.read_power(DATA / g["filename"])
    cal = ttrt.yfactor(freq, P_sky, P_amb, T_amb=T_AMB, T_sky=T_SKY)
    v = ttrt.velocity(freq) + ttrt.lsr_correction(row["l [deg]"], row["b [deg]"], row["UT"], location=LOCATION)
    T_line, _ = ttrt.baseline(v, cal["T_A"])
    meta = dict(time_ut=str(row["UT"]), l=float(row["l [deg]"]), b=float(row["b [deg]"]),
                T_sys=float(cal["T_sys"]), noise=float(ttrt.noise(v, T_line)))
    ttrt.save_calibrated(OUT, Path(row["filename"]).stem, meta, v, T_line)
tbl, spec = ttrt.load_calibrated(OUT)
print(f"{len(tbl)}개 저장 -> {OUT}")
tbl["name", "l", "b", "T_sys", "noise"][:6]
""",
], "02_calibration.ipynb")

# ============================================================================ 03
nb([
"""md:
# 03. 주제 A: 회전곡선과 은하의 질량

**질문.** 태양 안쪽에서 우리 은하는 얼마나 빨리 도는가? 그 속도로 반지름 $R$ 안의 질량을 잴 수 있는가?

**접선점 방법** (제1사분면, $0° < \\ell < 90°$, $b = 0°$). 원운동이면 시선 방향에서 은하중심에 가장 가까운 점
($R = R_0\\sin\\ell$)의 기체가 가장 큰 시선속도 $v_t$를 갖는다.

$$ V(R) = v_t + V_0 \\sin\\ell, \\qquad R = R_0\\sin\\ell, \\qquad M(<R) \\approx \\frac{V^2 R}{G} $$

($R_0$ = 8.2 kpc, $V_0$ = 230 km/s.)

**어려운 점: $v_t$를 어떻게 정의하나?** 스펙트럼의 양의 끝은 날카롭지 않다. 기체의 무작위 운동(~7–10 km/s),
채널 폭, 그리고 **빔의 크기**가 끝을 무디게 한다. 정의에 따라 $V$가 수십 km/s 달라진다.
아래는 한 가지 정의(일정한 온도 문턱)로 끝까지 가 본 예시다. 더 나은 정의를 찾는 것이 여러분의 과제다.
""",
SETUP,
"""
from pathlib import Path
from astropy.table import Table

CAL = Path("calibrated/camp2025_inner")          # 02에서 저장한 폴더 (내 데이터: calibrated/<내 폴더>)
tbl, spec = ttrt.load_calibrated(CAL)
first = (tbl["l"] > 10) & (tbl["l"] < 90) & (np.abs(tbl["b"]) < 5)
tbl = tbl[first]; tbl.sort("l")
print(f"제1사분면, |b| < 5°: {len(tbl)}개")
""",
"""md:
## 1. 스펙트럼과 문턱 속도
잡음을 줄이려고 16채널(≈10 km/s)씩 평균한 뒤, 가장 밝은 곳에서 양의 쪽으로 가면서 $T_A$가 처음 문턱 아래로 떨어지는 속도를 $v_t$로 잡는다.
문턱은 평균한 스펙트럼 잡음의 3배 이상이어야 한다 (아래 출력의 σ). 문턱을 2, 3, 4 K로 바꿨을 때의 차이를 **정의에 따른 불확도**로 쓴다.
""",
"""
THR = [2.0, 3.0, 4.0]                            # K
NSM = 16                                         # 평균할 채널 수
n = len(tbl); ncol = 4; nrow = int(np.ceil(n / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.6 * nrow), sharex=True)
rows = []
for a, r in zip(axs.flat, tbl):
    v, T = spec[r["name"]]
    Ts = ttrt.smooth(T, NSM)
    vt = [ttrt.v_threshold(v[(v > -50) & (v < 250)], Ts[(v > -50) & (v < 250)], thr) for thr in THR]
    rows.append((r["l"], *vt))
    a.plot(v, Ts, c="k", lw=1)
    for x, c in zip(vt, ("C0", "C3", "C2")):
        a.axvline(x, c=c, lw=1)
    a.axvline(ttrt.V0 * (1 - np.sin(np.radians(r["l"]))), c="0.6", ls=":", lw=1)
    a.set_title(f"l = {r['l']:.0f}°", fontsize=11); a.set_xlim(-100, 200); a.set_ylim(-2, None)
for a in axs.flat[n:]: a.axis("off")
fig.supxlabel(r"$v_{\\rm LSR}$ [km/s]  (세로선: 2, 3, 4 K 문턱 / 점선: 평탄 회전곡선의 $v_t$)"); plt.tight_layout(); plt.show()
rows = np.array(rows)
print("평균한 스펙트럼의 잡음 σ:", np.round([ttrt.noise(*spec[n]) / np.sqrt(NSM) for n in tbl["name"]], 2), "K")
""",
"""md:
## 2. 회전곡선
비교 자료: Eilers et al. (2019) — Gaia로 잰 $R$ = 5–25 kpc의 원운동 속도 (별의 운동, HI와 독립).
""",
"""
l, v1, v2, v3 = rows.T
R, V = ttrt.rotation_from_tangent(l, v2)
dV = np.abs(v1 - v3) / 2                         # 정의에 따른 불확도 (2 K vs 4 K)
eil = Table.read("reference_rotation_curve_eilers2019.csv", comment="#")

fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(R, V, yerr=dV, fmt="o", c="C3", capsize=3, label="우리 관측 (3 K 문턱)")
ax.errorbar(eil["R_kpc"], eil["vc_kms"], yerr=[eil["err_minus_kms"], eil["err_plus_kms"]], fmt=".", c="0.4",
            label="Eilers et al. 2019 (Gaia)")
ax.axhline(ttrt.V0, c="0.7", ls=":")
ax.set(xlabel="R [kpc]", ylabel="V(R) [km/s]", xlim=(0, 12), ylim=(0, 320)); ax.legend(); plt.show()
""",
"""md:
## 3. 역학적 질량
$M(<R) = V^2R/G$, 오차 전파: $\\delta M/M = 2\\,\\delta V/V$ ($R$의 오차는 지향 오차 $\\delta\\ell$로부터 $\\delta R = R_0\\cos\\ell\\,\\delta\\ell$).
""",
"""
dl = np.radians(5.0)                              # 지향 오차 [rad] (가정)
dR = ttrt.R0 * np.cos(np.radians(l)) * dl
M = ttrt.dynamical_mass(R, V)
dM = M * np.sqrt((2 * dV / V) ** 2 + (dR / R) ** 2)
for li, Ri, Mi, dMi in zip(l, R, M, dM):
    print(f"l = {li:4.0f}°  R = {Ri:4.1f} kpc   M(<R) = ({Mi/1e10:5.1f} ± {dMi/1e10:4.1f}) × 10^10 M_sun")
""",
"""md:
## 4. 더 나아가기 (점수가 갈리는 곳)

1. **빔의 영향.** TTRT의 빔은 약 40°다. ℓ = 30°를 겨눠도 ℓ = 10°–50°, b = −20°–20°의 기체가 섞인다.
   `ttrt.reference_spectrum(l, 0, fwhm=0)` (서베이 원본)과 `fwhm=40` (우리 빔)의 스펙트럼에 **같은 정의**를 적용하면 무엇을 알 수 있을까?
   빔 크기를 05 노트북에서 잰 값으로 바꾸면 결과가 얼마나 변할까?
2. **정의.** 문턱 대신 다른 정의(최대값의 일정 비율, 모형 맞춤 등)는? 각각 어떤 가정을 하는가?
3. **불확도 예산.** 잡음, 정의, 빔 크기, 지향 오차, ($R_0$, $V_0$)의 선택 중 무엇이 가장 큰가?
4. **해석.** 회전곡선이 평탄하면 질량은 $R$에 비례해서 늘어난다. 빛나는 별과 가스만으로 이 질량이 설명되는가?
""",
], "03_projectA_rotation_curve.ipynb")

# ============================================================================ 04
nb([
"""md:
# 04. 주제 B: HI 지도와 ℓ–v 도표

**질문.** 중성수소는 하늘에 어떻게 퍼져 있나? 태양 바깥쪽의 기체는 어떻게 움직이나?

$$ N_{\\rm HI} = 1.823\\times10^{18} \\int T_b\\,dv \\ \\ [{\\rm cm^{-2}}], \\qquad T_b \\approx T_A/\\eta $$
(광학적으로 얇은 HI 가정.) 태양 바깥쪽($R > R_0$)의 기체는 원운동이면
$$ v_{\\rm LSR} = \\left(\\frac{R_0}{R}V(R) - V_0\\right)\\sin\\ell\\cos b $$
이므로 ℓ < 180°에서 음, ℓ > 180°에서 양의 속도를 갖는다.

연습용 데이터: `demo_data/radiolab2026_calibrated` (KAIST RadioLab 2026년 5월, 20° 혼, ℓ = 142°–221°, 124개, 이미 보정됨).
""",
SETUP,
"""
from pathlib import Path
CAL = Path("demo_data/radiolab2026_calibrated")   # 내 데이터: Path("calibrated/<내 폴더>")
FWHM = 20.0                                        # 데모 혼 빔. TTRT: 05 노트북에서 잰 값
tbl, spec = ttrt.load_calibrated(CAL)
print(len(tbl), "pointings;  l =", np.round(tbl["l"].min()), "~", np.round(tbl["l"].max()))
""",
"""md:
## 1. 빔 효율 η
모든 지향에서 관측 $T_A$와 서베이 모형 $T_b$(같은 빔)를 비교해 η를 구한다. 분포의 폭은 지향 오차와 보정 오차를 반영한다.
""",
"""
eta = []
for r in tbl:
    v, T = spec[r["name"]]
    v_ref, T_ref = ttrt.reference_spectrum(r["l"], r["b"], fwhm=FWHM)
    Tm = np.interp(v, v_ref, T_ref); m = np.abs(v) < 120
    eta.append(np.sum(T[m] * Tm[m]) / np.sum(Tm[m] ** 2))
eta = np.array(eta); ETA = np.median(eta)
plt.hist(eta, bins=20); plt.axvline(ETA, c="C3")
plt.xlabel(r"$\\eta = T_A/T_b$"); plt.title(f"중앙값 η = {ETA:.2f}"); plt.show()
""",
"""md:
## 2. 기둥밀도 지도
""",
"""
N = np.array([ttrt.column_density(*spec[n]) for n in tbl["name"]]) / ETA
fig, ax = plt.subplots(figsize=(10, 4.5))
sc = ax.scatter(tbl["l"], tbl["b"], c=np.log10(N), s=60, cmap="magma")
ax.invert_xaxis(); ax.set(xlabel=r"$\\ell$ [deg]", ylabel=r"$b$ [deg]")
plt.colorbar(sc, label=r"$\\log_{10} N_{\\rm HI}$ [cm$^{-2}$]"); plt.show()
""",
"""md:
## 3. ℓ–v 도표
$|b| < 6°$인 지향만 모아 ℓ 순서로 늘어놓는다. 선은 평탄 회전곡선($V = V_0$)에서 반지름 $R$의 기체가 가질 속도다.
""",
"""
sel = np.abs(tbl["b"]) < 6
t = tbl[sel]; t.sort("l")
vg = np.arange(-120, 80, 1.0)
img = np.array([np.interp(vg, *spec[n]) for n in t["name"]]) / ETA
fig, ax = plt.subplots(figsize=(10, 5))
ax.pcolormesh(t["l"], vg, img.T, shading="nearest", cmap="magma")
lg = np.linspace(t["l"].min(), t["l"].max(), 200)
for R in (9, 11, 13, 16):
    ax.plot(lg, (ttrt.R0 / R - 1) * ttrt.V0 * np.sin(np.radians(lg)), c="w", ls="--", lw=1)
    ax.text(lg[-1], (ttrt.R0 / R - 1) * ttrt.V0 * np.sin(np.radians(lg[-1])), f" R = {R} kpc", color="w", fontsize=10,
            ha="left", va="bottom")
ax.invert_xaxis(); ax.set(xlabel=r"$\\ell$ [deg]", ylabel=r"$v_{\\rm LSR}$ [km/s]"); plt.show()
""",
"""md:
## 4. 더 나아가기 (점수가 갈리는 곳)

1. 40° 빔으로 은하 원반(두께 수 도)을 보면 위도 방향 단면은 어떻게 보일까? 서베이 원본(`fwhm=0`)과 비교해 보자.
   지도에서 **빔과 무관하게** 잴 수 있는 양은 무엇일까? (힌트: 넓은 영역의 총량)
2. ℓ–v 도표에서 페르세우스 팔(ℓ ≈ 100°–140°, $v$ ≈ −40 ~ −60 km/s)이 보이는가? 거리는 얼마인가?
3. 바깥 은하에서 회전 속도를 재려면 거리가 필요하다. 접선점이 없는 바깥 은하에서는 어떤 방법이 있을까?
4. η는 ℓ, b, 고도, 시간에 따라 변하나? 변한다면 왜?
""",
], "04_projectB_map_lv.ipynb")

# ============================================================================ 05
nb([
"""md:
# 05. 공통 과제: 태양으로 빔 재기

태양은 1.4 GHz에서 매우 밝다 (빔 중심에서 $T_A$ ≈ 15–60 K). 안테나를 태양 근처에서 방위각만 바꿔 가며
총전력을 재면 **빔의 단면**이 나온다. 이 FWHM은 03, 04에서 서베이 모형과 비교할 때 쓴다.

**관측 방법** (점심, 약 30분)

1. 태양의 고도·방위각을 구한다 (`ttrt.sun_altaz`).
2. 고도는 태양에 맞추고, 방위각을 태양 −60° ~ +60°에서 5°–10° 간격으로 바꾸며 하늘 프레임(10초)을 찍는다.
3. 처음과 끝에 ambient 프레임을 찍어 이득의 변화를 확인한다.
4. 각 프레임의 총전력(대역 중앙값)과 태양과의 각을 구해 Gaussian을 맞춘다.

방위각을 Δaz만큼 돌리면 하늘에서는 약 Δaz × cos(고도)만큼 움직인다. `ttrt.sun_offset` 이 이것을 계산해 준다.
""",
SETUP,
"""md:
## 1. 연습: 가상의 스캔 데이터
**(실제 관측이 아니라 만든 데이터다.)** FWHM 42°, 태양 25 K, 잡음 2%를 넣었다. 코드가 이 값을 되찾는지 확인하자.
""",
"""
rng = np.random.default_rng(1)
offset = np.arange(-60, 61, 7.5)
T_sys = 110.0
power = (T_sys + 25 * np.exp(-4 * np.log(2) * (offset - 3) ** 2 / 42 ** 2)) * (1 + 0.02 * rng.normal(size=offset.size))
fit = ttrt.fit_beam(offset, power)
x = np.linspace(-70, 70, 300)
plt.plot(offset, power, "o"); plt.plot(x, fit["model"](x), c="C3")
plt.xlabel("태양과의 각 [deg]"); plt.ylabel("총전력 (임의 단위)")
plt.title(f"FWHM = {fit['fwhm']:.1f} ± {fit['fwhm_err']:.1f}°,  중심 어긋남 = {fit['x0']:+.1f}°"); plt.show()
""",
"""md:
## 2. 실제 스캔
`01_observation` 으로 찍은 하늘 프레임 중 태양 스캔에 해당하는 것만 골라 `SCAN` 에 파일 이름을 넣는다.
관측 기록의 고도·방위각·시간으로 태양과의 각을 계산한다.
""",
"""
from pathlib import Path
DATA = Path("observations/group1/data")
SCAN = []                                          # 예: ["2027-01-05T03-10-00_200_33_sky.csv", ...]
if SCAN:
    log = ttrt.read_log(DATA / "log")
    rows = [log[log["filename"] == f][0] for f in SCAN]
    off = np.array([ttrt.sun_offset(r["alt [deg]"], r["az [deg]"], r["UT"]) for r in rows])
    tp = np.array([np.median(ttrt.read_power(DATA / f)[1]) for f in SCAN])
    fit = ttrt.fit_beam(off, tp)
    print(f"FWHM = {fit['fwhm']:.1f} ± {fit['fwhm_err']:.1f}°  (중심 어긋남 {fit['x0']:+.1f}°: 방위각 영점 오차)")
""",
"""md:
**생각해 볼 것.** 중심이 0°에서 어긋나면 무슨 뜻일까? (나침반, 자기 편각, 삼각대의 수평)
같은 방법으로 고도 방향도 재면 빔이 원형인지 알 수 있다.
""",
], "05_beam_sun_scan.ipynb")
