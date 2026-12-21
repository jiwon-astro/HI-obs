# Python 환경 준비 (2027 겨울학교 TTRT 프로젝트)

**겨울학교 전에 집에서** 1–4단계를 끝내고, `00_setup_check.ipynb`의 모든 셀이 실행되는지 확인해 오세요.
5단계(SDR 드라이버)는 관측용 노트북에만 필요하며 현장에서 조교와 함께 합니다.

필요한 것: 노트북 컴퓨터 (Windows 10/11 또는 macOS), 인터넷, 저장 공간 3 GB.

---

## 1. Miniforge 설치 (Python + 패키지 관리자)

이미 Anaconda나 Miniconda가 있으면 그것을 써도 됩니다. 2단계로 건너뛰세요.

- 다운로드: <https://github.com/conda-forge/miniforge> → *Download* 표에서 내 운영체제에 맞는 설치 파일
  - Windows: `Miniforge3-Windows-x86_64.exe`
  - macOS (M1–M4): `Miniforge3-MacOSX-arm64.sh`, macOS (Intel): `Miniforge3-MacOSX-x86_64.sh`
- Windows: 설치 파일을 실행하고 기본값으로 설치. 설치 후 시작 메뉴에서 **Miniforge Prompt**를 연다.
- macOS: 터미널에서
  ```bash
  bash ~/Downloads/Miniforge3-MacOSX-arm64.sh     # 질문에는 모두 yes
  ```
  터미널을 닫았다가 다시 연다.

확인: `conda --version` 을 입력해 버전이 나오면 성공.

## 2. 프로젝트 환경 만들기

Miniforge Prompt(Windows) 또는 터미널(macOS)에서 한 줄씩:

```bash
conda create -n ttrt python=3.11 numpy scipy matplotlib astropy jupyterlab tqdm git -y
conda activate ttrt
pip install "pyrtlsdr[lib]"
```

- `conda activate ttrt` 는 **창을 새로 열 때마다** 해야 한다. 프롬프트 앞에 `(ttrt)` 가 보이면 된다.
- `pyrtlsdr[lib]` 는 SDR을 다루는 라이브러리(librtlsdr)까지 같이 설치한다.

## 3. 코드 받기

```bash
cd 원하는_폴더            # 예: cd Documents
git clone -b winter2027 https://github.com/jiwon-astro/HI-obs.git
cd HI-obs
pip install -e .
```

git이 어려우면 조교가 나눠 주는 zip 파일을 풀고, 그 폴더에서 `pip install -e .` 만 실행해도 된다.

## 4. 실행 확인

```bash
cd winter2027
jupyter lab
```

브라우저가 열리면 `00_setup_check.ipynb` 를 열고 위에서부터 **Shift + Enter** 로 실행한다.
마지막에 스펙트럼 그림(회색 선과 빨간 선)이 나오면 준비 완료. 이어서 `02_calibration.ipynb` 도 끝까지 실행해 보자 (데모 데이터 사용).

## 5. SDR 드라이버 (관측용 노트북만, 현장에서)

TTRT의 SDR(RTL-SDR)을 USB에 꽂은 뒤:

- **Windows**: Zadig (<https://zadig.akeo.ie/>) 실행 → *Options → List All Devices* →
  `Bulk-In, Interface (Interface 0)` 선택 → 드라이버를 **WinUSB**로 하고 *Replace Driver*.
- **macOS**: 별도 드라이버 없음. 오류가 나면 `brew install librtlsdr` (Homebrew 필요).

확인: `00_setup_check.ipynb` 의 마지막 셀에서 `CHECK_SDR = True` 로 바꿔 실행 → `SDR 연결됨` 이 나오면 된다.

## 자주 생기는 문제

| 증상 | 해결 |
|---|---|
| `conda: command not found` | 1단계 뒤 터미널을 다시 열었는지 확인. Windows는 일반 cmd가 아니라 **Miniforge Prompt**에서 |
| `No module named 'ttrt'` | 노트북을 `winter2027` 폴더 안에서 열었는지 확인 |
| `No module named 'radio'` | `HI-obs` 폴더에서 `pip install -e .` 를 했는지 확인 |
| 그림의 한글이 □로 보임 | 무시해도 된다 (노트북은 Malgun Gothic, AppleGothic, NanumGothic 중 있는 글꼴을 자동으로 쓴다) |
| SDR을 못 찾음 | USB를 다른 포트에 꽂기, Zadig 드라이버 다시 설치, 다른 프로그램(SDR#, TTRT 앱)이 SDR을 쓰고 있지 않은지 확인 |
| `SSLError` 가 나며 설치 실패 | 학교/기관 네트워크 문제일 수 있다. 휴대폰 핫스팟으로 다시 시도 |
