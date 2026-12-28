# Python 환경 준비 (2027 겨울학교 TTRT 프로젝트)

**겨울학교 전에 집에서** 1–4단계를 끝내고, `00_setup_check.ipynb`의 모든 셀이 실행되는지 확인해 오세요.
5단계(SDR 연결)는 관측에 쓰는 노트북 컴퓨터에만 필요하며 현장에서 조교와 함께 합니다.
화면이 있는 안내는 `TTRT_Python_setup.pdf`를 보세요. 내용은 이 문서와 같습니다.

필요한 것: 노트북 컴퓨터 (Windows 10/11 또는 macOS 13 이상), 인터넷, 저장 공간 2 GB.
Python이나 Anaconda가 이미 있어도 그대로 따라 하면 됩니다.

---

## 1. uv 설치

[uv](https://docs.astral.sh/uv/)는 Python과 패키지를 함께 설치해 주는 프로그램입니다. Python을 따로 설치하지 않아도 됩니다.

터미널을 엽니다. Windows는 Windows 키를 누르고 `powershell`을 입력해 **Windows PowerShell**을, macOS는 ⌘ + Space를 누르고 **터미널**을 엽니다.
내 컴퓨터에 맞는 명령 하나를 붙여 넣고 Enter를 누릅니다.

Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

확인: 터미널 창을 **닫고 새로 연 뒤** `uv --version`을 입력해 버전이 나오면 성공.

## 2. 폴더와 패키지 준비

한 줄씩 입력합니다 (Windows와 macOS 공통).

```bash
uv init ttrt --no-package --python 3.13
cd ttrt
uv add numpy scipy matplotlib astropy jupyterlab
```

- 세 번째 명령이 Python 3.13과 패키지를 `ttrt` 폴더 안에 준비한다. 인터넷 속도에 따라 1–10분 걸린다.
- 폴더 위치: Windows는 `C:\Users\이름\ttrt`, macOS는 `/Users/이름/ttrt`.

## 3. 코드 넣기

조교가 나눠 주는 `HI-obs.zip`을 `ttrt` 폴더로 옮기고 압축을 풉니다 (Windows: 마우스 오른쪽 클릭 → *압축 풀기*, macOS: 더블 클릭).
아래처럼 `HI-obs` 폴더 바로 안에 `radio`와 `winter2027`이 보여야 합니다.

```
ttrt/
  pyproject.toml
  HI-obs/
    radio/
    winter2027/
```

## 4. 실행 확인

`ttrt` 폴더에서 실행합니다.

```bash
uv run jupyter lab
```

브라우저가 열리면 왼쪽 목록에서 `HI-obs` → `winter2027` → `00_setup_check.ipynb`를 열고 위에서부터 **Shift + Enter**로 실행한다.
스펙트럼 그림이 나오면 준비 완료. 이어서 `02_calibration.ipynb`도 끝까지 실행해 보자 (예시 자료 사용).

**다시 시작할 때**는 터미널을 새로 열고 두 줄만 입력한다. 설치는 다시 하지 않아도 된다.

```bash
cd ttrt
uv run jupyter lab
```

## 5. SDR 연결 (관측용 노트북 컴퓨터만, 현장에서)

`01_observation.ipynb`를 쓰려면 관측용 패키지가 더 필요하다. `ttrt` 폴더에서 한 줄씩 입력한다.

```bash
uv add "pyrtlsdr[lib]" tqdm
uv add ./HI-obs
```

TTRT의 SDR(RTL-SDR)을 USB에 꽂은 뒤:

- **Windows**: Zadig (<https://zadig.akeo.ie/>) 실행 → *Options → List All Devices* →
  `Bulk-In, Interface (Interface 0)` 선택 → 드라이버를 **WinUSB**로 하고 *Replace Driver*.
  키보드나 마우스 같은 다른 장치를 고르지 않는다.
- **macOS**: 별도 드라이버 없음. 오류가 나면 `brew install librtlsdr` (Homebrew 필요).

확인: `00_setup_check.ipynb`의 마지막 셀을 실행 → `SDR 연결됨`이 나오면 된다.

## 자주 생기는 문제

| 증상 | 해결 |
|---|---|
| `uv`를 찾을 수 없다고 나온다 | 터미널 창을 모두 닫고 새로 연다. 그래도 같으면 1단계를 다시 한다 |
| 브라우저가 열리지 않는다 | 터미널에 나온 `http://localhost:8888/lab?token=...` 주소를 복사해 브라우저에 붙여 넣는다 |
| `already initialized` 오류 | 폴더가 이미 있는 것이다. `cd ttrt`부터 이어서 한다 |
| `No module named 'numpy'` 등 | `ttrt` 폴더에서 `uv run jupyter lab`으로 실행했는지 확인 |
| `No module named 'ttrt'` | 노트북을 `HI-obs/winter2027` 폴더 안에서 열었는지 확인 |
| `No module named 'radio'`, `'rtlsdr'` | 5단계의 `uv add` 두 줄을 했는지 확인. 한 뒤에는 *Kernel → Restart Kernel* |
| SDR을 못 찾음 | USB를 다른 포트에 꽂기, Zadig 드라이버 다시 설치, 다른 프로그램(SDR#, TTRT 앱)이 SDR을 쓰고 있지 않은지 확인 |
| 설치 중 다운로드 실패, `SSLError` | 학교나 기관 네트워크 문제일 수 있다. 휴대폰 핫스팟으로 다시 시도 |
| Snapdragon 노트북 (Windows ARM) | 일부 패키지가 설치되지 않는다. [Google Colab](https://colab.research.google.com)을 쓴다 |
