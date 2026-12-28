"""TTRT Observation (2027 KAO 겨울학교).

노트북에서 `import ttrt` 로 불러 쓴다. 함수가 짧으니 결과가 이상하면 코드를 직접 읽어 보자.

    읽기        read_log, read_power
    교정        yfactor                     전력 -> 안테나 온도
    속도        velocity, lsr_correction    주파수 -> LSR 속도
    그림        smooth                      이동평균
    관측 계획   target_altaz, compass_to_true
"""
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.table import Table, vstack
from astropy.time import Time
from astropy.utils import iers

iers.conf.auto_download = False          # 인터넷이 없어도 동작한다 (속도 오차 < 0.01 km/s)
iers.conf.auto_max_age = None

F0 = 1420.40575177                       # 21 cm 선의 정지 주파수 [MHz]
C = 299792.458                           # 빛의 속도 [km/s]
LAT, LON = 34.55, 127.45                 # 국립고흥청소년우주체험센터의 위도, 경도 [deg] (근삿값)
MAG_DECL = -8.6                          # 고흥의 자기 편각 [deg]: 진북 방위각 = 나침반 방위각 + MAG_DECL


# ------------------------------------------------------------------
def read_log(log_dir):
    """관측 기록 log_*.csv 를 모두 읽어 시간순 표로 만든다."""
    log = vstack([Table.read(p, format="csv", delimiter="\t") for p in sorted(Path(log_dir).glob("log_*.csv"))])
    log.sort("UT")
    return log


def read_power(filename):
    """스펙트럼 파일 하나를 읽는다. -> 주파수 [MHz], 전력 (임의 단위)"""
    t = Table.read(filename, format="csv", delimiter="\t")
    freq, power = np.asarray(t["frequency"], float), np.asarray(t["power"], float)
    if freq[0] > 1e6:                    # 관측 프로그램은 주파수를 Hz로 저장한다
        freq = freq / 1e6
    return freq, power


# ------------------------------------------------------------------ 
def yfactor(freq, P_source, P_gnd, T_gnd=290.0, T_sky=10.0, line=(1420.0, 1420.8)):
    """Y-factor 교정. -> Y, T_sys [K], T_A(freq) [K]

    P_gnd = G (T_gnd + T_sys),  P_sky = G (T_sky + T_sys),  Y = P_gnd / P_sky
    P_sky 는 천체를 본 스펙트럼에서 선이 없는 주파수(line 바깥)의 전력을 쓴다.
    T_A 에는 T_sky 가 더해져 있다 (T_A = T_source + T_sky)."""
    off = (freq < line[0]) | (freq > line[1])
    off &= (freq > freq.min() + 0.15) & (freq < freq.max() - 0.15)      # 대역의 양 끝은 쓰지 않는다
    Y = np.median(P_gnd[off] / P_source[off])
    T_sys = (T_gnd - Y * T_sky) / (Y - 1)
    T_A = (T_gnd + T_sys) * P_source / P_gnd - T_sys
    return Y, T_sys, T_A


# ------------------------------------------------------------------ 
def velocity(freq):
    """도플러 효과: v = c (f0 - f) / f0 [km/s]. 멀어지면 +"""
    return C * (F0 - freq) / F0


def lsr_correction(l, b, time_utc, lat=LAT, lon=LON):
    """관측한 속도에 더하면 LSR 기준 속도가 되는 값 [km/s].

    (1) 지구의 자전과 공전   (2) 태양의 특이 운동 (U, V-V0, W) = (-11.1, 12.24, 7.25) km/s"""
    c = SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic")
    site = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg)
    v_earth = c.radial_velocity_correction("barycentric", obstime=Time(time_utc), location=site).to_value(u.km / u.s)
    U, V, W = -11.1, 12.24, 7.25
    l, b = np.radians(l), np.radians(b)
    v_sun = -U * np.cos(l) * np.cos(b) + V * np.sin(l) * np.cos(b) + W * np.sin(b)
    return v_earth + v_sun


# ------------------------------------------------------------------ 
def smooth(T, n=8):
    """이웃한 n 개 채널의 평균 (채널 폭 0.62 km/s, n = 8 이면 약 5 km/s)"""
    return np.convolve(T, np.ones(n) / n, mode="same")


# ------------------------------------------------------------------ 
def target_altaz(l, b, time_utc, lat=LAT, lon=LON):
    """은하 좌표 (l, b) -> 고도, 방위각(진북 기준), 나침반으로 맞출 방위각 [deg]"""
    site = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg)
    aa = SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic").transform_to(AltAz(obstime=Time(time_utc), location=site))
    return aa.alt.deg, aa.az.deg, (aa.az.deg - MAG_DECL) % 360


def compass_to_true(az_compass):
    """나침반으로 읽은 방위각 -> 진북 기준 방위각 [deg]"""
    return (az_compass + MAG_DECL) % 360
