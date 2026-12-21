# 2027 KAO 겨울학교: TTRT로 우리 은하 재기

국립고흥청소년우주체험센터, 2027년 1월 5–8일. 탁상형 전파망원경(TTRT, 21 cm 혼 안테나 + SDR)으로
중성수소(HI) 21 cm 선을 관측하고, 조별로 과학 결과를 내는 프로젝트의 코드다.
설치는 [`SETUP.md`](SETUP.md).

## 노트북

| 순서 | 노트북 | 내용 | 데모 데이터 |
|---|---|---|---|
| 0 | `00_setup_check.ipynb` | 설치·SDR 연결 확인 | — |
| 1 | `01_observation.ipynb` | 지금 볼 수 있는 방향, 관측 (ambient + 하늘) | — |
| 2 | `02_calibration.ipynb` | Y-factor → $T_A$ → LSR 속도 → 기저선, 서베이와 비교, 저장 | `camp2025_inner` |
| 3 | `03_projectA_rotation_curve.ipynb` | **주제 A** 접선점 방법 → 회전곡선 → 역학적 질량 | 02의 결과 |
| 4 | `04_projectB_map_lv.ipynb` | **주제 B** 빔 효율, 기둥밀도 지도, ℓ–v 도표 | `radiolab2026_calibrated` |
| 5 | `05_beam_sun_scan.ipynb` | **공통** 태양으로 빔 크기 재기 | 가상 데이터 |

모든 분석 함수는 `ttrt.py` 한 파일에 있다. 짧은 함수들이니 결과가 이상하면 직접 읽어 보자.

## 폴더

```
winter2027/
  ttrt.py                       분석 함수
  reference_spectra.npz         LAB 서베이를 0(원본)/30/40/50° 빔으로 본 스펙트럼 (l 0–250°, b −50–50°, 5° 간격)
  reference_rotation_curve_eilers2019.csv   비교용 회전곡선 (Eilers et al. 2019, Gaia)
  demo_data/                    연습용 데이터 (아래)
  observations/<조>/data/       내가 관측한 데이터 (01이 만든다)
  calibrated/<폴더>/            보정한 스펙트럼 (02가 만든다)
  tools/                        조교용 스크립트 (데모 데이터, 기준 스펙트럼, 노트북 생성)
```

## 데모 데이터

- `demo_data/camp2025_inner/`: 2025 서울대 자연과학캠프 혼 안테나 관측 (2025-08-04 UT, 서울대).
  ℓ = 14°–89°, b ≈ 0° 하늘 22개, ambient 2개. 같은 방향의 프레임을 중앙값으로 합친 파워 스펙트럼과 관측 기록.
- `demo_data/radiolab2026_calibrated/`: KAIST 전파천문 실험(RadioLab) 2026년 5월 관측 (20° 혼).
  ℓ = 142°–221°, 124개. 이미 $T_A(v_{\rm LSR})$로 보정된 결과.

데모 데이터는 TTRT가 아닌 다른 혼 안테나로 얻은 것이다. 빔 크기(약 20°)와 장소가 다르다.

## 규칙 (해커톤)

- AI 도구(ChatGPT, Claude 등) 사용 가능. 단, **최종 발표에서 모든 식과 그림을 조원 누구나 설명할 수 있어야 한다.**
  AI가 쓴 코드는 무엇을 하는지 확인하고, 사용한 프롬프트의 요지를 보고서에 적는다.
- 서베이 자료(`reference_spectra.npz`)는 보정과 비교에 써도 된다. 단, **결과는 우리가 관측한 데이터에서 나와야 한다.**
  서베이 스펙트럼을 그대로 결과로 내면 안 된다.
- 제출: `calibrated/` 폴더, 분석 노트북, 결과 요약 1쪽 (질문, 방법, 결과와 불확도, 해석).

## 기준값

$R_0$ = 8.2 kpc, $V_0$ = 230 km/s, 고흥 (34.55°N, 127.45°E, 현장 GPS로 확인), 자기 편각 −8.6°.
