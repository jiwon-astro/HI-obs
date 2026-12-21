"""TTRT HI 관측 분석 도구 (2027 KAO 겨울학교, 국립고흥청소년우주체험센터).

노트북에서 `import ttrt` 로 불러 쓴다. 함수마다 하는 일이 하나뿐이고 짧으니, 결과가 이상하면 코드를 직접 읽어 보자.

흐름:  파워 스펙트럼 (P_sky, P_amb)  --yfactor-->  T_A(f)  --velocity-->  T_A(v_LSR)
       --baseline-->  선 스펙트럼  -->  (A) 접선속도 -> 회전곡선, 질량   (B) 기둥밀도, l-v 도표
"""
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body
from astropy.table import Table, vstack
from astropy.time import Time
from astropy.utils import iers

iers.conf.auto_download = False          # 오프라인에서도 동작 (속도 보정 오차 < 0.01 km/s)
iers.conf.auto_max_age = None

HERE = Path(__file__).resolve().parent
F0 = 1420.40575177                       # HI 정지 주파수 [MHz]
C = 299792.458                           # 광속 [km/s]
R0, V0 = 8.2, 230.0                      # 태양-은하중심 거리 [kpc], 태양의 회전속도 [km/s]
G = 4.30091e-6                           # 중력상수 [kpc (km/s)^2 / M_sun]
# 국립고흥청소년우주체험센터 (대략값: 현장에서 GPS로 확인)
GOHEUNG = EarthLocation.from_geodetic(lon=127.45 * u.deg, lat=34.55 * u.deg, height=50 * u.m)
MAG_DECL = -8.6                          # 고흥의 자기 편각 [deg] (서편): 진북 방위각 = 나침반 방위각 + MAG_DECL


# ======================================================================== 1. 읽기
def read_power(files):
    """파워 스펙트럼 CSV(frequency, power) 여러 개를 읽어 중앙값을 낸다. -> freq [MHz], power"""
    files = [files] if isinstance(files, (str, Path)) else list(files)
    powers = []
    for f in files:
        t = Table.read(f, format="csv", delimiter="\t")
        freq = np.asarray(t["frequency"], float)
        powers.append(np.asarray(t["power"], float))
    return freq, np.median(powers, axis=0)


def read_log(log_dir):
    """관측 기록(log_*.csv)을 모두 읽어 시간순으로 합친다."""
    logs = [Table.read(p, format="csv", delimiter="\t") for p in sorted(Path(log_dir).glob("log_*.csv"))]
    log = vstack(logs)
    log.sort("UT")
    return log


# ======================================================================== 2. 온도 보정 (Y-factor)
def yfactor(freq, P_sky, P_amb, T_amb=290.0, T_sky=10.0, line=(1420.0, 1420.8)):
    """P = G (T + T_sys) 를 두 번 쓴다.
         ambient(흡수체/땅):  P_amb = G (T_amb + T_sys)
         선이 없는 하늘:      P_off = G (T_sky + T_sys)
    Y = P_amb / P_off  ->  T_sys = (T_amb - Y T_sky) / (Y - 1)
    채널마다 G(f) = P_amb(f) / (T_amb + T_sys) 로 나누면 대역 모양(bandpass)도 같이 지워진다.
    반환: dict(Y, T_sys, T_A)  (T_A는 하늘 전체 온도: 선 + T_sky + 연속파)"""
    off = ~((freq > line[0]) & (freq < line[1])) & (freq > freq.min() + 0.15) & (freq < freq.max() - 0.15)
    Y = np.median(P_amb[off] / P_sky[off])
    T_sys = (T_amb - Y * T_sky) / (Y - 1)
    T_A = (T_amb + T_sys) * P_sky / P_amb - T_sys
    return {"Y": Y, "T_sys": T_sys, "T_A": T_A}


# ======================================================================== 3. 주파수 -> 속도
def velocity(freq):
    """도플러 효과 (전파 관례): v = c (f0 - f) / f0  [km/s], 멀어지면 +"""
    return C * (F0 - freq) / F0


def lsr_correction(l, b, time_utc, location=GOHEUNG):
    """관측소 기준 속도 -> LSR 기준 속도로 바꿀 때 더하는 값 [km/s].
    (1) 지구의 자전·공전 (barycentric 보정, astropy)
    (2) 태양의 고유운동 (U, V, W) = (11.1, 12.24, 7.25) km/s (Schönrich et al. 2010)를 시선 방향으로 투영"""
    c = SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic")
    v_bary = c.radial_velocity_correction("barycentric", obstime=Time(time_utc), location=location).to_value(u.km / u.s)
    lr, br = np.radians(l), np.radians(b)
    v_sun = 11.1 * np.cos(lr) * np.cos(br) + 12.24 * np.sin(lr) * np.cos(br) + 7.25 * np.sin(br)
    return v_bary + v_sun


# ======================================================================== 4. 기저선
def baseline(v, T, line=(-160.0, 170.0), vmin=-260.0, vmax=320.0, deg=3):
    """선이 없는 속도 구간(line 바깥, vmin~vmax 안쪽)에 다항식을 맞추고 뺀다. -> (T - 기저선, 기저선)"""
    off = ((v < line[0]) | (v > line[1])) & (v > vmin) & (v < vmax) & np.isfinite(T)
    p = np.polyfit(v[off], T[off], deg)
    base = np.polyval(p, v)
    return T - base, base


def smooth(T, n=5):
    """n 채널 이동평균 (잡음 줄이기). 채널 폭 0.62 km/s x 8 ≈ 5 km/s"""
    return np.convolve(T, np.ones(n) / n, mode="same")


def noise(v, T, line=(-160.0, 170.0), vmin=-260.0, vmax=320.0):
    """선이 없는 구간의 표준편차 [K]"""
    off = ((v < line[0]) | (v > line[1])) & (v > vmin) & (v < vmax)
    return np.nanstd(T[off])


# ======================================================================== 5. 측정
def v_threshold(v, T, thr, side=+1):
    """가장 밝은 채널에서 출발해 바깥쪽으로 가면서 T가 처음으로 thr [K] 아래로 떨어지는 속도.
    side=+1: 양의 쪽(제1사분면), -1: 음의 쪽.  '처음' 떨어지는 곳을 쓰는 이유: 선 밖의 잡음 봉우리를 피하려고.
    thr는 (평균한 스펙트럼의) 잡음의 3배 이상으로 잡자."""
    i = np.argsort(v)
    v, T = v[i], T[i]
    if side < 0:
        v, T = -v[::-1], T[::-1]
    k = int(np.nanargmax(T))
    below = np.nonzero(T[k:] < thr)[0]
    if T[k] < thr or len(below) == 0:
        return np.nan
    j = k + below[0]
    return side * np.interp(thr, [T[j], T[j - 1]], [v[j], v[j - 1]])


def column_density(v, T_b, vmin=-160.0, vmax=170.0):
    """광학적으로 얇을 때 N_HI = 1.823e18 ∫ T_b dv  [cm^-2]  (T_b [K], v [km/s])"""
    m = (v > vmin) & (v < vmax)
    i = np.argsort(v[m])
    trapz = getattr(np, "trapezoid", None) or np.trapz       # numpy < 2.0 호환
    return 1.823e18 * trapz(T_b[m][i], v[m][i])


def rotation_from_tangent(l, v_t):
    """접선점 방법 (제1사분면, b = 0): R = R0 sin l,  V(R) = v_t + V0 sin l"""
    s = np.sin(np.radians(l))
    return R0 * s, v_t + V0 * s


def dynamical_mass(R, V):
    """구형 근사 M(<R) = V^2 R / G  [태양질량]"""
    return V ** 2 * R / G


# ======================================================================== 6. 서베이 모형 (LAB)과 비교
_REF = None


def reference_spectrum(l, b, fwhm=40.0):
    """LAB 서베이를 FWHM [deg]의 Gaussian 빔으로 평균한 T_b 스펙트럼. -> v [km/s], T_b [K]
    fwhm = 0 이면 LAB 원본(36')의 가장 가까운 격자점. 격자: l 0~250 (5° 간격), b -50~50 (5°), fwhm 0/30/40/50."""
    global _REF
    if _REF is None:
        d = np.load(HERE / "reference_spectra.npz")
        _REF = {k: d[k] for k in d.files}
    L, B, F, T = _REF["l"], _REF["b"], _REF["fwhm"], _REF["T"]
    k = int(np.argmin(np.abs(F - fwhm)))
    if abs(F[k] - fwhm) > 1:
        # 빔 크기 사이는 선형 보간
        k1 = np.searchsorted(F, fwhm); k0 = k1 - 1
        w = (fwhm - F[k0]) / (F[k1] - F[k0])
        return _REF["v"], (1 - w) * _bilinear(L, B, T[k0], l, b) + w * _bilinear(L, B, T[k1], l, b)
    if F[k] == 0:
        i, j = np.argmin(np.abs(L - l)), np.argmin(np.abs(B - b))
        return _REF["v"], T[k, i, j]
    return _REF["v"], _bilinear(L, B, T[k], l, b)


def _bilinear(L, B, T, l, b):
    l = np.clip(l, L[0], L[-1]); b = np.clip(b, B[0], B[-1])
    i = min(np.searchsorted(L, l, side="right") - 1, len(L) - 2)
    j = min(np.searchsorted(B, b, side="right") - 1, len(B) - 2)
    x, y = (l - L[i]) / (L[i + 1] - L[i]), (b - B[j]) / (B[j + 1] - B[j])
    return (1 - x) * (1 - y) * T[i, j] + x * (1 - y) * T[i + 1, j] + (1 - x) * y * T[i, j + 1] + x * y * T[i + 1, j + 1]


# ======================================================================== 7. 관측 계획
def target_altaz(l, b, time_utc, location=GOHEUNG):
    """은하좌표 (l, b) -> 고도, 방위각(진북 기준), 나침반으로 맞출 방위각(자북 기준)."""
    aa = SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic").transform_to(
        AltAz(obstime=Time(time_utc), location=location))
    az = aa.az.deg
    return aa.alt.deg, az, (az - MAG_DECL) % 360


def compass_to_true(az_compass):
    """나침반(자북 기준)으로 읽은 방위각 -> 진북 기준 방위각. 관측 프로그램에는 진북 기준 값을 넣는다."""
    return (az_compass + MAG_DECL) % 360


def altaz_to_galactic(alt, az, time_utc, location=GOHEUNG):
    """안테나의 고도, 방위각(진북 기준) -> 은하좌표 (l, b)"""
    c = SkyCoord(alt=alt * u.deg, az=az * u.deg, frame=AltAz(obstime=Time(time_utc), location=location))
    g = c.galactic
    return g.l.deg, g.b.deg


def sun_separation(l, b, time_utc, location=GOHEUNG):
    """(l, b)와 태양 사이의 각 [deg]. 30° 안쪽이면 태양 연속파가 수 K~수십 K 섞인다."""
    s = get_body("sun", Time(time_utc), location)
    s = SkyCoord(ra=s.ra, dec=s.dec, frame="icrs")
    return SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic").separation(s).deg


# ======================================================================== 8. 빔 측정 (태양 스캔)
def sun_altaz(time_utc, location=GOHEUNG):
    """태양의 고도, 방위각(진북 기준) [deg]"""
    t = Time(time_utc)
    aa = get_body("sun", t, location).transform_to(AltAz(obstime=t, location=location))
    return aa.alt.deg, aa.az.deg


def sun_offset(alt, az, time_utc, location=GOHEUNG):
    """안테나 방향 (alt, az)와 태양 사이의 각 [deg]. 안테나가 태양보다 동쪽(방위각이 큼)이면 +, 서쪽이면 −."""
    s_alt, s_az = sun_altaz(time_utc, location)
    t = Time(time_utc)
    a = SkyCoord(alt=alt * u.deg, az=az * u.deg, frame=AltAz(obstime=t, location=location))
    s = SkyCoord(alt=s_alt * u.deg, az=s_az * u.deg, frame=AltAz(obstime=t, location=location))
    sign = np.sign(((np.asarray(az) - s_az + 180) % 360) - 180)
    return sign * a.separation(s).deg


def fit_beam(offset_deg, power):
    """각도 차이(offset)에 따른 총전력을 Gaussian + 상수로 맞춰 빔의 FWHM [deg]을 구한다."""
    from scipy.optimize import curve_fit
    f = lambda x, A, x0, fw, c: A * np.exp(-4 * np.log(2) * (x - x0) ** 2 / fw ** 2) + c
    p0 = (np.ptp(power), offset_deg[np.argmax(power)], 40.0, np.min(power))
    p, cov = curve_fit(f, offset_deg, power, p0=p0, maxfev=20000)
    return dict(A=p[0], x0=p[1], fwhm=abs(p[2]), c=p[3], fwhm_err=np.sqrt(cov[2, 2]), model=lambda x: f(x, *p))


# ======================================================================== 9. 보정된 스펙트럼 저장/읽기
def save_calibrated(out_dir, name, meta, v, T):
    """보정 결과를 out_dir/name.csv (v_lsr, T_A) 와 out_dir/pointings.csv (메타데이터 한 줄)에 저장."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    Table({"v_lsr": v, "T_A": T}).write(out_dir / f"{name}.csv", overwrite=True)
    row = {"name": name, **meta}
    p = out_dir / "pointings.csv"
    tbl = Table.read(p) if p.exists() else None
    if tbl is not None:
        tbl = tbl[tbl["name"] != name]
        tbl.add_row([row.get(c, np.nan) for c in tbl.colnames])
    else:
        tbl = Table(rows=[row])
    tbl.write(p, overwrite=True)


def load_calibrated(out_dir):
    """save_calibrated로 저장한 결과 -> (pointings 표, {name: (v, T_A)})"""
    out_dir = Path(out_dir)
    tbl = Table.read(out_dir / "pointings.csv")
    spec = {}
    for n in tbl["name"]:
        t = Table.read(out_dir / f"{n}.csv")
        spec[str(n)] = (np.asarray(t["v_lsr"]), np.asarray(t["T_A"]))
    return tbl, spec
