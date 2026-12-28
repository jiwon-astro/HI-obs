# 처음 하는 Python 준비

TTRT로 관측한 자료를 분석하려면 노트북 컴퓨터에 Python이 필요합니다. 아래 순서대로 **복사해서 붙여 넣기**만 하면 됩니다.

- **언제:** 겨울학교에 오기 전에 집에서 1–4단계를 마칩니다. 5단계는 현장에서 조교와 함께 합니다.
- **걸리는 시간:** 약 20분 (대부분은 기다리는 시간입니다)
- **준비물:** Windows 10/11 또는 macOS 13 이상인 노트북 컴퓨터, 인터넷, 저장 공간 2 GB
- Python이나 Anaconda가 이미 있어도 지우지 말고 그대로 따라 하면 됩니다.

| 단계 | 하는 일 | 이렇게 되면 성공 |
|---|---|---|
| [1](#1단계-uv-설치하기) | uv 설치하기 | `uv 0.14.0`처럼 버전이 나옴 |
| [2](#2단계-작업-폴더-만들기) | 작업 폴더 만들기 | `+`로 시작하는 줄이 여러 개 나옴 |
| [3](#3단계-관측-코드-넣기) | 관측 코드 넣기 | `radio`와 `winter2027`이 보임 |
| [4](#4단계-실행해-보기) | 실행해 보기 | 스펙트럼 그림이 나옴 |

막히면 아래의 [문제가 생기면](#문제가-생기면)을 보고, 그래도 안 되면 **화면 전체를 캡처해서 장지원 조교에게 보내 주세요.**
혼자 오래 붙잡고 있지 않고, 꼭 조교에게 연락하세요.

---

## 시작하기 전에

**Terminal 여는 방법**

- **Windows:** 키보드의 Windows 키를 누르고 `powershell`을 입력한 뒤 **Windows PowerShell**을 클릭합니다.
- **Mac:** `⌘ + Space`를 누르고 `터미널`을 입력한 뒤 Enter를 누릅니다.

**쓰는 방법**

1. 이 문서의 회색 상자에 있는 명령을 복사합니다. 상자 오른쪽 위의 복사 버튼을 눌러도 됩니다.
2. 터미널에 붙여 넣습니다. Windows는 `Ctrl + V` 또는 마우스 오른쪽 클릭, Mac은 `⌘ + V`입니다.
3. **Enter**를 누릅니다.
4. 글자가 멈추고 `>`(Windows)나 `%`(Mac)로 끝나는 줄이 다시 나오면 끝난 것입니다. 그다음 명령을 넣습니다.

> 명령이 여러 줄이면 인내심을 가지고 **한 줄씩** 입력합니다. 앞의 명령이 끝나기 전에는 다음 명령을 넣지 않습니다.

---

## 1단계. uv 설치하기

**uv**는 Python과 필요한 패키지를 한꺼번에 설치해 주는 프로그램입니다.

**1. 운영 체제별 실행 방법**

Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Mac:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

`everything's installed!`라는 글이 나오면 설치된 것입니다.

**2. 확인**
터미널 창을 닫고 새로 엽니다. 새 창에서만 uv를 쓸 수 있기 때문에, 기존 창이 아닌 반드시 새 창을 사용하세요.

```bash
uv --version
```

✅ **성공:** `uv 0.14.0`처럼 uv와 숫자가 나옵니다. 숫자는 달라도 됩니다.

---

## 2단계. 작업 폴더 만들기

`ttrt`라는 폴더를 만들고, 그 안에 Python과 패키지를 준비합니다.

**1. ttrt 폴더 만들기**

```bash
uv init ttrt --no-package --python 3.13
```

**2. 만든 폴더로 이동.**

```bash
cd ttrt
```

명령을 넣는 줄에 `ttrt`가 보이면 폴더에 들어온 것입니다. 예: `PS C:\Users\이름\ttrt>`

**3. Python과 패키지를 설치합니다.** 인터넷 속도에 따라 1–10분 걸립니다. 끝날 때까지 창을 닫지 않습니다.

```bash
uv add numpy scipy matplotlib astropy jupyterlab
```

✅ **성공:** 마지막에 아래처럼 `+`로 시작하는 줄이 여러 개 나옵니다.

```
 + webcolors==26.12.1
 + websocket-client==1.9.2
```

---

## 3단계. 관측 코드 넣기

**1. 코드 다운로드** 👉 [관측 코드 받기 (zip)](https://github.com/jiwon-astro/HI-obs/archive/refs/heads/winter2027.zip)

**2. 압축 풀기** Windows는 파일을 마우스 오른쪽 클릭 → **압축 풀기**, Mac은 더블 클릭합니다.

**3. 바로 안에 `radio`와 `winter2027`이 보이는 폴더를 찾아, 이름을 `HI-obs`로 바꿉니다.**
Windows에서는 `HI-obs-winter2027` 폴더 안에 같은 이름의 폴더가 하나 더 있습니다. 이 **안쪽 폴더**의 이름을 바꾸면 됩니다.

**4. `HI-obs` 폴더를 `ttrt` 폴더 안으로 옮깁니다.** `ttrt` 폴더는 터미널에 아래 명령을 넣으면 열립니다.

Windows:

```powershell
explorer .
```

Mac:

```bash
open .
```

**5. 확인**

```bash
ls HI-obs
```

✅ **성공:** `radio`와 `winter2027`이 보입니다.

❌ `HI-obs-winter2027`이 보이면 바깥쪽 폴더를 옮긴 것입니다. 3번으로 돌아가 안쪽 폴더로 다시 합니다.

---

## 4단계. 실행해 보기

**1. JupyterLab을 켭니다.** JupyterLab은 인터넷 브라우저에서 Python 코드를 쓰고 실행하는 프로그램입니다.

```bash
uv run jupyter lab
```

잠시 기다리면 브라우저가 저절로 열립니다.

<img src="images/jupyterlab_start.png" width="620" alt="JupyterLab 첫 화면. 왼쪽은 파일 목록, 오른쪽은 새로 만들기 버튼">

- 왼쪽은 **파일 목록**입니다. `ttrt` 폴더의 내용이 보이고, 3단계에서 넣은 `HI-obs` 폴더도 여기에 나옵니다.
- 터미널 창은 **닫지 말고 그대로 둡니다.** 닫으면 JupyterLab도 꺼집니다.
- Jupyter news 알림을 받겠냐고 물으면 **No**를 누릅니다.

**2. Jupyter 노트북 실행하기** 왼쪽 목록에서 `HI-obs` → `winter2027` → `00_setup_check.ipynb`를 차례로 더블 클릭합니다.
여기서 **노트북**은 설명과 코드가 함께 있는 파일을 말합니다.

**3. 코드를 실행하기** 맨 위의 칸을 클릭하고 **Shift + Enter**를 누릅니다. 누를 때마다 한 칸씩 실행됩니다.
칸 왼쪽에 `[*]`가 보이면 실행 중이고, `[1]`처럼 숫자로 바뀌면 끝난 것입니다. 처음에는 1분쯤 걸릴 수 있습니다.

✅ **성공:** 아래와 같은 스펙트럼 그림이 나옵니다. **준비가 끝났습니다!**

<img src="images/setup_check.png" width="420" alt="설치 확인 그림. 가운데가 높은 스펙트럼">

마지막 칸에서 `SDR 라이브러리가 설치되지 않았습니다.`라고 나오는 것은 **정상**입니다. 현장에서 할 일입니다.

시간이 있으면 `02_calibration.ipynb`도 끝까지 실행해 보세요. 예시 자료로 교정 과정을 미리 볼 수 있습니다.

---

## 끝낼 때와 다시 시작할 때

**끝낼 때:** `Ctrl + S`(Mac은 `⌘ + S`)로 저장하고, 브라우저와 터미널 창을 닫습니다.

**다시 시작할 때:** 설치는 다시 하지 않습니다. 터미널을 새로 열고 두 줄만 넣습니다.

```bash
cd ttrt
```

```bash
uv run jupyter lab
```

---

## 5단계. 망원경 연결하기 (현장에서 조교와 함께)

관측에 쓰는 노트북 컴퓨터만 합니다. 집에서는 하지 않아도 됩니다.

**1. 관측용 패키지를 설치** `ttrt` 폴더에서 한 줄씩 넣습니다.

```bash
uv add "pyrtlsdr[lib]" tqdm
```

```bash
uv add ./HI-obs
```

**2. 수신기(SDR)를 USB에 연결하기**

**3. 드라이버 설치 (Windows만).**

1. [Zadig](https://zadig.akeo.ie/)을 내려받아 실행합니다.
2. **Options → List All Devices**를 선택합니다.
3. 목록에서 `Bulk-In, Interface (Interface 0)`을 고릅니다.
4. 드라이버가 **WinUSB**인지 확인하고 **Replace Driver**를 누릅니다.

> ⚠️ 키보드나 마우스 같은 다른 장치를 고르면 그 장치가 작동하지 않을 수 있습니다. 누르기 전에 조교에게 확인받으세요.

**4. 확인** `00_setup_check.ipynb`의 마지막 칸을 다시 실행합니다.

✅ **성공:** `SDR 연결됨`이 나옵니다. 이제 `01_observation.ipynb`로 관측할 수 있습니다.

---

## 문제가 생기면

빨간 글씨가 나와도 컴퓨터가 고장 난 것은 아닙니다. 아래에서 비슷한 증상을 찾아보세요.

**설치할 때**

| 증상 | 해결 방법 |
|---|---|
| `uv`를 찾을 수 없다고 나온다 (`not recognized`, `command not found`) | 터미널 창을 모두 닫고 새로 엽니다. 그래도 같으면 1단계를 다시 합니다 |
| `already initialized`라고 나온다 | 폴더가 이미 있는 것입니다. `cd ttrt`부터 이어서 합니다 |
| 다운로드가 실패한다, `SSLError`가 나온다 | 같은 명령을 다시 넣어 봅니다. 학교 인터넷이면 휴대폰 핫스팟으로 바꿔 봅니다 |
| Snapdragon 노트북이다 (Windows ARM) | 일부 패키지가 설치되지 않습니다. 아래의 Google Colab을 씁니다 |

**실행할 때**

| 증상 | 해결 방법 |
|---|---|
| 브라우저가 열리지 않는다 | 터미널에 나온 `http://localhost:8888/lab?token=...` 주소를 복사해 브라우저에 붙여 넣습니다 |
| `No module named 'numpy'` | `cd ttrt`를 한 뒤에 `uv run jupyter lab`을 했는지 확인합니다 |
| `No module named 'ttrt'` | 노트북 파일이 `winter2027` 폴더 안에 있는지 확인합니다. 밖으로 옮기면 실행되지 않습니다 |
| `No module named 'radio'` 또는 `'rtlsdr'` | 5단계의 두 명령을 넣고, JupyterLab 메뉴에서 **Kernel → Restart Kernel**을 누릅니다 |
| 수신기를 찾지 못한다 | USB를 뺐다가 다른 곳에 꽂습니다. SDR#처럼 수신기를 쓰는 다른 프로그램이 켜져 있으면 끕니다 |

**Mac에서 수신기를 찾지 못하면** `brew install librtlsdr`이 필요할 수 있습니다. 조교에게 물어보세요.

### 아무래도 안 되면: Google Colab

설치 없이 브라우저에서 Python을 쓰는 방법입니다. Google 계정이 필요하고, 망원경은 연결할 수 없습니다.

1. [colab.research.google.com](https://colab.research.google.com)에 들어가 로그인합니다.
2. **업로드**를 눌러 `02_calibration.ipynb`를 올립니다.
3. 왼쪽의 폴더 아이콘을 눌러 `ttrt.py`를 올립니다.
4. 같은 곳에 `example_data` 폴더를 만들고, 그 안에 `log` 폴더도 만들어 자료 파일을 같은 구조로 올립니다.

올린 파일은 연결이 끊기면 지워지므로, 결과는 바로 내려받아 두세요.
