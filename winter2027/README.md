# Table-top Radio Telescope - 2027 KAO Winter School

이 코드는 Table-top Radio Telescope (TTRT) 를 활용한 우리 은하 중성수소 21 cm 방출선을 관측하고 분석하는데 사용한다.

| 노트북 | 내용 |
|---|---|
| `00_setup_check.ipynb` | 설치 확인, SDR 연결 확인 |
| `01_observation.ipynb` | 고도와 방위각 계산, 스펙트럼 관측, 관측 기록 확인 |
| `02_calibration.ipynb` | 자료 읽기와 그리기, Y-factor 교정, LSR 속도, 결과 저장 |

주제 A와 B의 분석 코드는 들어 있지 않다. `02_calibration.ipynb`가 저장한 스펙트럼에서 시작해 조별로 작성한다.
`HI-obs/radio`는 SDR로 스펙트럼을 얻고 관측 log를 쓰는 패키지다. (관심 있는 사람은 해당 코드를 사용해도 좋다.)

## 파일 형식

- 스펙트럼: `frequency` [Hz], `power` (arbitrary units). `ttrt.read_power`는 주파수를 MHz로 바꾸어 돌려준다.
- 관측 log `log_날짜.csv`: 시각(UT), 종류(`sky`, `gnd`), 고도와 방위각, 은하 좌표, 파일 이름.
- Calibrated 스펙트럼: `v_lsr` [km/s], `T_A` [K].
