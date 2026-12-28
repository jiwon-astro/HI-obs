# 2027 KAO 겨울학교: TTRT 관측 코드

TTRT로 21 cm 스펙트럼을 얻고 교정하는 기본 코드다. 설치는 [`SETUP.md`](SETUP.md)를 본다.

| 노트북 | 내용 |
|---|---|
| `00_setup_check.ipynb` | 설치 확인, SDR 연결 확인 |
| `01_observation.ipynb` | 고도와 방위각 계산, 스펙트럼 관측, 관측 기록 확인 |
| `02_calibration.ipynb` | 자료 읽기와 그리기, Y-factor 교정, LSR 속도, 결과 저장 |

주제 A와 B의 분석 코드는 들어 있지 않다. `02_calibration.ipynb`가 저장한 스펙트럼에서 시작해 조별로 작성한다.

```
winter2027/
  ttrt.py                        기본 함수 (읽기, 교정, 속도, 관측 계획)
  example_data/                  예시 스펙트럼과 관측 기록
  observations/조 이름/data/     관측한 스펙트럼 (01이 만든다)
  observations/조 이름/data/log/ 관측 기록 (01이 만든다)
  calibrated/                    교정한 스펙트럼 (02가 만든다)
```

`HI-obs/radio`는 SDR로 스펙트럼을 얻고 관측 기록을 쓰는 패키지다. 01 노트북이 이 패키지를 쓴다.

## 파일 형식

- 스펙트럼: `frequency` [Hz], `power` (임의 단위). 탭으로 구분한 CSV 파일이다. `ttrt.read_power`는 주파수를 MHz로 바꾸어 돌려준다.
- 관측 기록 `log_날짜.csv`: 시각(UT), 종류(`sky`, `gnd`), 고도와 방위각, 은하 좌표, 파일 이름. 탭으로 구분한다.
- 교정한 스펙트럼: `v_lsr` [km/s], `T_A` [K]. 쉼표로 구분한다.

제출물과 채점 기준은 강의자료를 따른다.
