# SignLens

농인과 공공기관 직원이 수어통역사 없이 기본적인 질문과 답변을 주고받을 수 있게 돕는 쌍방향 통역 시제품입니다. 2026 파밍톤에서 OpenHands 팀이 개발합니다.

## 1. 프로젝트 소개

### 주요 기능

| 순위 | 기능             | 내용                                                                 |
| ---- | ---------------- | -------------------------------------------------------------------- |
| 1    | 음성 → 자막      | 직원의 말을 태블릿에 큰 글씨로 표시합니다.                           |
| 2    | 수어 → 음성      | 수어 단어를 인식해 문장으로 만들고, 농인이 확인하면 음성으로 냅니다. |
| 3    | 음성 → 수어 영상 | 정해진 안내 문장을 수어 영상으로 보여줍니다. (1 · 2순위 완료 후)     |

### 처리 흐름

```
농인 → 직원
스마트폰 촬영 → 좌표 추출 → 단어 인식 → LLM 문장화(문장마다 1회) → 태블릿에서 확인 → 음성 출력

직원 → 농인
음성 인식 → 태블릿 자막
```

### 시연 범위

- **장면**: 지하철역에서 역무원에게 문의
- **단어**: 교통카드, 충전, 방법, 엘리베이터, 어디 (최대 10개)
- **입력 방식**: `SIGNLENS_INPUT_MODE=conversation`은 대화의 시작과 끝에만 버튼을 누르고 문장은 자동으로 나눕니다. `word`(기본값)는 버튼을 눌러 한 단어씩 입력합니다.

### 개발 환경

Python 3.11, FastAPI, WebSocket을 쓰고, 화면은 빌드 없는 정적 HTML과 JS입니다. 노트북 1대에서 서버를 띄우고 스마트폰과 태블릿은 브라우저로 접속합니다.

```
pip install -r server/requirements.txt
cp .env.example .env
python -m server
```

- 태블릿: `https://노트북IP:8443/`, 스마트폰 촬영: `https://노트북IP:8443/capture/`
- 모델 없이도 `SIGNLENS_MOCK=1`(기본값)로 단어 → 문장 → 확인 → 음성 흐름이 동작합니다.
- `SIGNLENS_INPUT_MODE=conversation`으로 실행하면 대화 모드가 켜집니다. `.env.example`의 `SIGNLENS_SENTENCE_PAUSE`(문장 끝 판단 시간)와 `SIGNLENS_MAX_SENTENCE`(한 문장 최대 길이)로 조절합니다.
- 학습 모델 쓰기: `pip install -r model/requirements.txt` 후 `model/train_sign_model.ipynb`가 만든 `signlens_model.zip`을 `models/sign_model/`에 넣고, `.env`에 `SIGNLENS_MOCK=0`과 `SIGNLENS_RECOGNIZER=model`(또는 `agree`)을 적은 뒤 서버를 다시 켭니다. 시작할 때 실제로 쓰는 인식 방식이 한 줄로 나옵니다. 모델과 `data/`는 커밋하지 않습니다.
- 흐름 확인: `pip install -r eval/requirements.txt` 후 `python eval/smoke.py`

**테스트 명령** (저장소 루트에서)

```
python eval/test_conversation.py            # 대화 모드(문장 2개, 다시, 수동 문장 끝, 15초 제한)와 단어 모드 확인
python model/test_word_recognition.py      # 합성 좌표로 기준 동작 생성과 단어 인식 확인
python eval/test_real_word.py              # SIGNLENS_MOCK=0 단어 모드(합성 좌표, 프레임 밀림 처리)
python eval/test_real_conversation.py      # SIGNLENS_MOCK=0 대화 모드(짧은 멈춤, window 방식)
python eval/test_confidence.py             # 낮은 인식 확률이 retry로 바뀌는지 확인
node eval/test_confirm.js                  # 확인 버튼 전 음성 없음, 다시 버튼, 다시 표현해 주세요 확인
node eval/test_caption.js                  # 직원 음성 자막 로직 확인(가짜 인식기 사용, 실제 마이크는 쓰지 않음)
```

- 좌표 추출 테스트(Python 3.14, MediaPipe 1.4.0에서 확인): `pip install -r model/requirements.txt pytest` 후 `python -m pytest model`
- 좌표 전용 촬영 테스트: `pip install -r model/requirements.txt pytest httpx` 후 `python -m pytest model server`. 실제 촬영은 `python -m server`를 띄우고 스마트폰에서 `/capture/record.html`을 연다(`models/`에 모델 3개가 있어야 한다). 사전학습 모델이 없으면 실제 모델 테스트 1개만 건너뜁니다.

#### 스마트폰과 태블릿에서 HTTPS 열기

스마트폰 카메라와 마이크는 HTTPS에서만 열립니다. **시연은 Windows 핫스팟(`192.168.137.1`)을 기본으로 합니다.** 발표장 와이파이는 IP가 바뀔 수 있고 기기 사이 접속을 막는 곳도 있습니다.

**1. 인증서 만들기** (노트북에서 한 번)

1. [mkcert](https://github.com/FiloSottile/mkcert)를 설치하고(`winget install FiloSottile.mkcert`) 관리자 권한이 아닌 터미널에서 `mkcert -install`을 실행합니다.
2. 현재 와이파이 IP를 확인합니다(`ipconfig`의 Wi-Fi 항목 IPv4).
3. `mkdir certs` 후 `mkcert -key-file certs/key.pem -cert-file certs/cert.pem localhost 127.0.0.1 192.168.137.1 노트북IP`를 실행합니다. 노트북IP는 2번에서 확인한 주소입니다.
4. **IP가 바뀌면 3번을 다시 실행합니다.** 인증서에 없는 주소로 접속하면 경고가 뜹니다. 서버는 다시 켭니다.

**2. 핫스팟 켜기**

1. Windows 설정 → 네트워크 및 인터넷 → 모바일 핫스팟을 켭니다.
2. 스마트폰과 태블릿을 이 핫스팟에 연결합니다. 노트북 주소는 보통 `192.168.137.1`입니다(`ipconfig`에서 "로컬 영역 연결*"으로 확인).
3. 윈도우 방화벽에서 TCP 8443 포트 인바운드를 허용합니다(관리자 PowerShell): `New-NetFirewallRule -DisplayName SignLens -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow`

**3. 접속 주소** (`python -m server` 실행 후)

- 태블릿: `https://192.168.137.1:8443/`
- 스마트폰: `https://192.168.137.1:8443/capture/`
- 같은 와이파이를 쓸 때는 `192.168.137.1`을 노트북IP로 바꿉니다.

**4. 루트 인증서 설치** (경고 없이 열려면 스마트폰과 태블릿에 설치)

`mkcert -CAROOT`가 알려 주는 폴더의 `rootCA.pem`만 기기로 옮깁니다. **`rootCA-key.pem`은 옮기거나 공유하지 않습니다.**

- 안드로이드: `rootCA.pem`을 `rootCA.crt`로 이름을 바꿔 옮긴 뒤 설정 → 보안 → 암호화 및 자격 증명 → 인증서 설치 → CA 인증서(기기마다 메뉴 이름이 다릅니다)에서 선택합니다. 크롬에서 인증서 경고가 사라지는지 확인합니다.
- 아이폰·아이패드: `rootCA.pem`을 AirDrop이나 메일로 옮겨 열고 설정 → 일반 → VPN 및 기기 관리에서 프로파일을 설치합니다. 그다음 설정 → 일반 → 정보 → 인증서 신뢰 설정에서 mkcert 항목을 **켭니다.** 이 단계를 빼면 설치만 되고 신뢰되지 않습니다.
- 설치가 어렵다면 경고 화면에서 고급 → 계속 진행으로 접속합니다. 접속은 되지만 기기에 따라 카메라가 막힐 수 있습니다.

**접속이 안 될 때 확인할 것**

- 서버 창에 `https://0.0.0.0:8443`이 떠 있나요? `인증서가 없어 HTTP로 뜬다`가 보이면 `certs/cert.pem`, `certs/key.pem`이 없는 것입니다.
- 스마트폰이 노트북 핫스팟(또는 같은 와이파이)에 연결돼 있나요? 모바일 데이터를 끄고 시험합니다.
- 방화벽 8443 규칙이 켜져 있고 네트워크 프로필(공용, 개인)에 적용되나요?
- 주소의 `https://`와 `:8443`, 스마트폰은 끝의 `/capture/`를 빠뜨리지 않았나요?
- 인증서 경고가 계속되면 접속한 IP가 인증서에 있는지 확인하고, 없으면 1번 3단계를 다시 실행합니다. 아이폰은 인증서 신뢰 설정도 확인합니다.
- 카메라가 안 열리면 브라우저의 사이트 권한에서 카메라를 허용합니다.
- 노트북에서 `curl`이 `CRYPT_E_NO_REVOCATION_CHECK`로 실패하면 `curl --ssl-no-revoke`를 씁니다. mkcert 인증서에는 폐기 목록이 없어서 생기는 현상이고 서버 문제가 아닙니다.

`certs/`와 `.env`는 커밋하지 않습니다.

API 키는 환경 변수로 관리하고 `.env`는 Git에 커밋하지 않습니다.

### 데이터

AI 허브의 「수어 영상」 데이터셋을 사용합니다. 이 데이터는 한국지능정보사회진흥원의 사업 결과입니다.

- 승인받은 팀원의 노트북에서만 사용하고, 저장소 · 외부 서버 · LLM에 올리지 않습니다.
- 수어 입력 영상은 저장하지 않습니다. 좌표를 추출한 뒤 바로 폐기합니다.

---

## 2. 폴더 구조

```
sign-lens/
├── capture/   # 스마트폰 촬영 화면, 영상 전송, 글래스 연결(선택)
├── model/     # 좌표 추출, 전처리, 학습, 추론
├── server/    # API, 문장화
├── web/       # 태블릿 화면, 자막, 음성 입출력
├── eval/      # 시연 대본, 정확도 · 응답 시간 측정
├── docs/      # 라이선스 목록, AI 사용 기록
├── data/      # 데이터 (커밋 금지)
└── models/    # 학습 결과 (커밋 금지)
```

모듈 사이에 주고받는 데이터 형식은 [CLAUDE.md](CLAUDE.md)의 "모듈 사이의 데이터 형식"을 따릅니다.

---

## 3. 개발 가이드

### 브랜치 전략 및 워크플로우

**이슈 기반 워크플로우**를 따르고, `main` 단일 브랜치를 기준으로 합니다.

- **`main`**: 기본 브랜치 (모든 작업물이 병합되는 기준 브랜치). 시연할 수 있는 상태를 유지합니다.

#### 작업 워크플로우

1. **이슈 생성**: 작업 시작 전 GitHub Issues에서 [이슈 템플릿](.github/ISSUE_TEMPLATE)을 사용해 이슈를 생성하고 **이슈 번호**를 발급받습니다.
2. **브랜치 생성**: 최신 `main` 브랜치에서 이슈 번호를 포함한 작업 브랜치를 생성합니다.
3. **작업 및 PR**: 작업 완료 후 `main`을 대상(base)으로 PR을 생성하고, 담당자가 실행 결과를 확인한 뒤 머지합니다.

> Claude Code는 작업 브랜치에 커밋과 push까지 할 수 있습니다. **머지만 사람이 직접** 합니다.

#### 브랜치 명명 규칙

`브랜치타입/#이슈번호-작업내용` 형식으로 작성합니다. (**이슈 번호 필수**)

| 접두사      | 용도                     | 예시                             |
| ----------- | ------------------------ | -------------------------------- |
| `feat/`     | 신규 기능 개발           | `feat/#12-speech-caption`        |
| `fix/`      | 버그 수정                | `fix/#34-camera-reconnect`       |
| `refactor/` | 기능 변경 없는 코드 개선 | `refactor/#56-landmark-pipeline` |
| `docs/`     | 문서 수정                | `docs/#78-update-readme`         |
| `chore/`    | 기타 설정 및 단순 작업   | `chore/#90-add-gitignore`        |

### Git 커밋 컨벤션 (Commit Message)

커밋 메시지는 작업의 성격을 한눈에 알 수 있도록 아래의 태그를 사용합니다.

- **형식**: `태그: 설명`
- **예시**: `feat: 직원 음성 자막 화면 추가`
- 설명은 한국어로, 무엇을 했는지 한 줄로 작성합니다. 끝에 마침표를 붙이지 않습니다.
- 하나의 커밋에는 하나의 목적만 담습니다.

| **태그**     | **설명**                          |
| :----------- | :-------------------------------- |
| **feat**     | 새로운 기능 추가                  |
| **fix**      | 버그 수정                         |
| **refactor** | 기능 변경 없는 코드 수정/리팩토링 |
| **chore**    | 빌드 설정, 의존성 업데이트 등     |
| **docs**     | 문서 수정 (README, 주석 등)       |
| **test**     | 테스트 코드 추가 및 수정          |

### 이슈 컨벤션 (Issue)

[이슈 템플릿](.github/ISSUE_TEMPLATE)에 맞춰 작성합니다. 제목은 템플릿이 붙여주는 태그로 시작합니다.

| 템플릿          | 제목 태그    | 라벨          |
| --------------- | ------------ | ------------- |
| Feature Request | `[FEAT]`     | `Feature ✨`  |
| Bug Report      | `[BUG]`      | `Fix 🐜`      |
| Refactoring     | `[REFACTOR]` | `Refactor 🛠️` |
| Documentation   | `[DOCS]`     | `Docs 📃`     |
| Chore           | `[CHORE]`    | `Chore 🧹`    |

### PR 컨벤션 (Pull Request)

PR은 [PR 템플릿](.github/pull_request_template.md)에 맞춰 작성합니다.

- **제목**: `[FEAT]`, `[FIX]`, `[REFACTOR]`, `[DOCS]`, `[CHORE]` 태그로 시작합니다.
  - 예시: `[FEAT] 직원 음성 인식 및 태블릿 자막 표시 기능 구현`
- **본문 구성**

| 섹션                     | 내용                                                     |
| ------------------------ | -------------------------------------------------------- |
| 📸 작업 내용             | 작업한 내용을 두괄식으로 작성                            |
| 🎞️ 주요 코드 설명        | 설명이 필요한 코드 위주로 작성 (없으면 생략)             |
| 🖥️ 구현화면              | 바뀐 화면의 캡처 첨부 (화면 변경이 없으면 생략)          |
| ✅ 체크리스트            | 실행 결과, 커밋 금지 파일, 데이터 형식, 라이선스 등 확인 |
| 🔗 연결된 이슈           | `Connected: #이슈번호` 형식으로 작성                     |
| 📚 참고자료              | 있으면 작성, 없으면 제목까지 삭제                        |
| 💬 기타 더 이야기해볼 점 | 있으면 작성, 없으면 제목까지 삭제                        |
