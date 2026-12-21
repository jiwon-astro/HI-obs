"""(조교용) LAB 서베이에서 reference_spectra.npz 를 만든다.  학생은 실행할 필요 없음.

필요: LAB 전천 큐브 lab250.fit.gz (AIfA, 0.5° 격자, 1.03 km/s).
    python make_reference.py /path/to/lab250.fit.gz
결과: ../reference_spectra.npz
  T[fwhm, l, b, v]: fwhm = 0 (LAB 원본, 가장 가까운 0.5° 격자점), 30, 40, 50 deg 의 Gaussian 빔 평균 T_b
  l = 0..250 (5°), b = -50..50 (5°), |v| <= 160 km/s
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

OUT = Path(__file__).resolve().parents[1] / "reference_spectra.npz"
FWHM = [0.0, 30.0, 40.0, 50.0]
LG, BG = np.arange(0, 251, 5.0), np.arange(-50, 51, 5.0)


def main(lab_file):
    with fits.open(lab_file) as f:
        h, data = f[0].header, f[0].data                    # (v, b, l)
    ax = lambda k: h[f"CRVAL{k}"] + (np.arange(h[f"NAXIS{k}"]) + 1 - h[f"CRPIX{k}"]) * h[f"CDELT{k}"]
    l, b, v = np.mod(ax(1), 360), ax(2), ax(3) / 1e3
    keep = np.abs(v) <= 160
    data = data[keep]
    # 1° grid for the beam averages (every second pixel; the beams are 30-50°)
    il, jb = np.arange(0, 720, 2), np.arange(0, 361, 2)
    cube = data[:, jb][:, :, il].transpose(2, 1, 0).astype(np.float32)     # (l, b, v)
    L1, B1 = np.radians(l[il])[:, None], np.radians(b[jb])[None, :]
    T = np.zeros((len(FWHM), len(LG), len(BG), keep.sum()), np.float32)
    for i, l0 in enumerate(LG):
        for j, b0 in enumerate(BG):
            ii = np.argmin(np.abs(((l - l0 + 180) % 360) - 180)); jj = np.argmin(np.abs(b - b0))
            T[0, i, j] = data[:, jj, ii]
            cosd = (np.sin(np.radians(b0)) * np.sin(B1)
                    + np.cos(np.radians(b0)) * np.cos(B1) * np.cos(L1 - np.radians(l0)))
            d = np.degrees(np.arccos(np.clip(cosd, -1, 1)))
            for k, fw in enumerate(FWHM[1:], 1):
                w = np.exp(-4 * np.log(2) * (d / fw) ** 2) * np.cos(B1)
                w[d > 2.5 * fw] = 0
                I, J = np.nonzero(w)
                T[k, i, j] = np.tensordot(w[I, J], cube[I, J], axes=(0, 0)) / w.sum()
        print(f"l = {l0:5.1f} done", flush=True)
    np.savez_compressed(OUT, l=LG, b=BG, fwhm=np.array(FWHM), v=v[keep].astype(np.float32), T=T.astype(np.float16),
                        source=np.array("LAB (Kalberla et al. 2005), lab250.fit; Gaussian beams on a 1 deg grid"))
    print("saved", OUT, OUT.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main(sys.argv[1])
