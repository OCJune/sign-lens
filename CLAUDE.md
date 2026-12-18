# SignLens

장애인 등록을 문의하는 농인과 공공기관 직원이 수어통역사 없이 기본 질문과 답변을 주고받는 쌍방향 통역 시제품이다. 해커톤 발표에서 아래 시연 대본이 끊기지 않고 돌아가는 것이 목표다. 기능을 늘리기보다 이 장면을 안정시키는 쪽을 택한다.

## 반드시 지켜야 할 규칙

- NEVER: AI 허브 데이터(원본, 일부, 변환본)를 외부로 보내지 말 것. Claude도 외부 LLM이므로 `data/` 안의 파일을 Read, cat, head, grep으로 열지 않는다. 확인이 필요하면 키 이름, 배열 크기, 개수만 출력하는 스크립트를 만들어 실행한다.
- NEVER: AI 허브 데이터로 하는 학습은 승인받은 팀원의 노트북에서만 한다. Colab 같은 해외 클라우드에 올리거나 거기서 학습하지 않는다.
- NEVER: 수어 입력 영상이나 프레임을 파일로 저장하지 말 것. 디버깅용 `cv2.imwrite`, `VideoWriter`, `MediaRecorder`도 금지한다. 메모리에서 좌표를 뽑은 뒤 바로 버린다.
- NEVER: `data/`, `models/`, `.env`, 기획 문서(hwp, hwpx, pdf, docx), 대화 기록을 커밋하지 말 것. 저장소가 공개되어 있으므로 커밋한 내용은 누구나 볼 수 있다고 보고, 계획서 원문을 옮겨 적지 않는다.
- NEVER: 상위 폴더의 사업계획서 원본과 카카오톡 기록을 열지 말 것. 필요한 내용은 이 파일에 있다.
- IMPORTANT: 번역용 LLM에는 인식한 단어 배열과 의문문 여부만 보낸다. 좌표, 영상, 이름, 음성 인식 결과는 보내지 않는다.
- IMPORTANT: API 키는 환경변수로만 읽는다. 브라우저로 내려가는 코드에 넣지 말고 서버에서 호출한다.
- YOU MUST: 농인이 태블릿에서 확인 버튼을 누른 뒤에만 음성을 출력한다. 자동 재생 경로를 만들지 않는다.
- YOU MUST: 인식 확률이 기준값보다 낮으면 단어를 추측해서 내보내지 말고 "다시 표현해 주세요"를 띄운다.

## 범위와 우선순위

1. 음성 → 자막: 직원의 말을 태블릿에 큰 글씨로 표시
2. 수어 → 음성: 단어 인식, 문장화, 확인, 음성 출력
3. 음성 → 수어 영상: 정해진 안내 문장만. 1, 2순위가 시연 대본을 통과하기 전에는 시작하지 않는다.

- 단어는 `장애인`, `등록`, `방법`, `서류`, `어디` 5개가 필수이고 최대 10개까지 늘린다. 표기는 국립국어원 한국수어사전의 표제어를 따른다.
- 입력 방식은 `SIGNLENS_INPUT_MODE`로 고른다. `conversation`은 대화의 시작과 끝에만 버튼을 누르고 문장 구분은 자동으로 한다. `word`(기본값)는 버튼을 눌러 한 단어씩 입력하는 대체 수단이고, 두 방식 모두 동작해야 한다.
- 대화 모드에서 문장 끝은 손이 내려가거나 거의 멈춘 채 `SIGNLENS_SENTENCE_PAUSE`초(기본 1.2)가 지나면 정한다. 자동 구분이 실패하면 사람이 `문장 끝` 버튼을 누른다.
- 스마트폰이 글래스 시점을 대신한다. 글래스가 없어도 전체 기능이 동작해야 한다.
- 로그인, DB, 배포, 관리자 화면은 요청받기 전에는 만들지 않는다.

## 처리 흐름

```
농인 → 직원
스마트폰 카메라 → 노트북 서버: 프레임을 좌표로 바꾸기 → 단어 인식
  단어 모드: 단어마다 시작·끝 버튼 → 입력 완료 → LLM 문장화 1회
  대화 모드: 대화 시작 → 손 멈춤으로 단어와 문장 구분 → 문장마다 LLM 문장화 1회 → 대화 끝까지 반복
  → 태블릿: 단어와 문장 표시 → [확인] 음성 출력 / [다시] 재입력

직원 → 농인
브라우저 음성 인식 → 태블릿 자막
```

### 대화 모드 상태 흐름

```
대기(idle) → 수어 중(signing) → 문장 확인 중(confirming) → [확인] 음성 출력(speaking) → 직원 답변(reply) → 수어 중
                                         └ [다시] → 수어 중
```

- `conversation_start`로 대기에서 수어 중이 되고, `conversation_end`는 어느 상태에서든 대기로 돌린다.
- 수어 중에만 프레임을 인식에 쓴다. 문장 확인 중, 음성 출력 중, 직원 답변 중에는 서버가 프레임을 버린다. 확인 버튼으로 뻗는 손이 수어로 인식되면 안 된다.
- 음성 출력 중에는 직원 음성 인식도 멈춘다. 스피커 소리가 자막으로 잡히면 안 된다.
- 한 문장이 `SIGNLENS_MAX_SENTENCE`초(기본 15)를 넘으면 끊고 `retry`를 보낸다. 임시 인식기(`SIGNLENS_MOCK=1`)는 프레임 수만 센다. 실제 인식(`SIGNLENS_MOCK=0`)은 프레임을 좌표로 바꾼 뒤 바로 버리고, 좌표는 지금 인식 중인 단어 구간(대화 모드의 `window` 방식은 현재 문장) 동안만 메모리에 둔다.
- 촬영 중 표시는 스마트폰과 태블릿에 항상 보인다. 카메라가 켜졌는지와 수어를 보고 있는지를 글자로 알린다.

- LLM은 문장마다 한 번만 호출한다. 대화 모드는 문장이 끝난 직후, 단어 모드는 입력 완료 뒤에 부른다. 프롬프트에 "입력에 없는 내용은 덧붙이지 않는다"를 넣는다.
- LLM이 오류를 내거나 늦으면 미리 준비한 문장 틀로 대신한다. 화면이 멈추면 안 된다.
- LLM은 Google Gemini API다. 키는 `GEMINI_API_KEY`, 모델 이름은 `LLM_MODEL`(기본 `gemini-3.1-flash-lite`), 응답을 기다리는 시간은 `LLM_TIMEOUT_SEC`(기본 2초)로 서버 환경변수에서만 읽는다. Gemini API는 10초 미만의 요청 기한을 거부하므로 HTTP 기한은 최소 10초로 두고, 2초 제한은 서버의 대기 시간 제한으로 지킨다. 키가 없으면 문장 틀만 쓴다. LLM은 `{sentence, used_words, need_retry}` JSON으로 답하게 하고, JSON이 아니거나 입력에 없는 단어를 썼거나 `need_retry`가 true이면 문장 틀로 대신한다. 서버는 시작할 때 클라이언트를 미리 만들어 첫 호출 지연을 줄인다.
- 의문문 여부는 눈썹과 고개의 움직임으로 판단하는 것이 목표다. 아직 없어서 실제 인식(`SIGNLENS_MOCK=0`) 결과의 `is_question`은 항상 `false`다.

## 폴더와 담당

| 폴더               | 내용                                             |
| ------------------ | ------------------------------------------------ |
| `capture/`         | 스마트폰 촬영 화면, 영상 전송, 글래스 연결(선택) |
| `model/`           | 좌표 추출, 전처리, 학습, 추론                    |
| `server/`          | API, 문장화                                      |
| `web/`             | 태블릿 화면, 자막, 음성 입출력                   |
| `eval/`            | 시연 대본, 정확도와 응답 시간 측정               |
| `data/`, `models/` | 데이터와 학습 결과(커밋 금지)                    |

- 맡은 폴더 밖을 고쳐야 하면 먼저 무엇을 왜 바꾸는지 말하고 확인을 받는다.

## 모듈 사이의 데이터 형식

실제 모델이 없어도 이 형식의 임시 데이터로 전체 흐름을 먼저 연결하고, 기능을 하나씩 실제 구현으로 바꾼다. 임시 구현은 환경변수로 켜고 끌 수 있게 남겨 둔다.

```jsonc
// 단어 인식 결과. status가 "retry"이면 word는 null
{ "status": "ok", "word": "등록", "confidence": 0.91, "is_question": false }

// 대화 모드 문장 결과. 실패하면 status는 "retry", words는 []. 태블릿과 스마트폰이 받는다
{ "type": "utterance", "id": 1, "status": "ok", "words": [{ "word": "서류", "confidence": 0.8 }], "is_question": true }

// 문장화 요청과 응답. source는 "llm" 또는 "template". 대화 모드는 sentence 이벤트에 id가 붙는다
{ "words": ["장애인", "등록", "방법"], "is_question": true }
{ "sentence": "장애인 등록은 어떻게 하나요?", "source": "llm" }

// 자막. final이 false이면 인식 중인 글
{ "text": "신청서와 장애인진단서 등을", "final": false }
```

### 스마트폰 → 서버 영상 전송 (`/ws/capture`)

- 바이너리 메시지 1개가 JPEG 프레임 1장이다. 캔버스에서 약 15fps로 만들고 `MediaRecorder`는 쓰지 않는다.
- 단어 모드: 텍스트 메시지는 `{"type": "word_start"}`와 `{"type": "word_end"}`다. 두 신호 사이의 프레임이 한 단어 구간이다.
- 대화 모드(`SIGNLENS_INPUT_MODE=conversation`): `conversation_start`, `conversation_end`, 자동 구분이 실패할 때 사람이 누르는 `sentence_end`를 보낸다. 프레임은 대화 중 계속 보내고, 서버는 `signing` 상태의 프레임만 쓴다.
- 서버는 프레임을 메모리에서 좌표로 바꾼 뒤 바로 버리고, 단어 모드에서는 `word_end`에 단어 인식 결과 형식으로 응답한다.
- 단어 모드에서 태블릿은 `/ws/events`로 `{"type": "word", ...인식 결과}`와 `{"type": "sentence", ...문장}`을 받는다.
- 대화 모드에서 태블릿과 스마트폰은 `{"type": "state", "state": "idle|signing|confirming|speaking|reply", "recognizing": bool}`, `utterance`, `sentence`를 받는다. 태블릿은 `/ws/events`로 `conversation_start`, `conversation_end`, `confirm`, `speak_done`, `again`, `reply_done`을 서버에 보낸다.
- `SIGNLENS_MOCK=1`일 때만 `word_end`와 `sentence_end`에 `"mock_retry": true`를 넣어 다시 입력 상황을 만들 수 있다. 대화 모드에서는 `{"type": "mock_hands_down"}`으로 "손이 내려감"을 흉내 낸다.

### 좌표 전용 촬영 (`/ws/record`, 화면은 `/capture/record.html`)

- 스마트폰 → 서버 텍스트: `{"type": "record_start", "word", "speaker"(s01 형식), "is_question", "mirrored"}`, `{"type": "record_stop"}`, `{"type": "record_cancel"}`. 사이의 바이너리 메시지는 JPEG 프레임 1장이다.
- 서버 → 스마트폰: `{"type": "recording", "frames", "hands"}`(5프레임마다), `{"type": "saved", "file", "frames", "hand_frames", "pose_frames", "face_frames"}`, `{"type": "error", "message"}`.
- 서버는 프레임을 메모리에서 좌표로 바꾸고 바로 버린다. 저장하는 것은 좌표 npz뿐이다. 촬영 중에만 좌표를 메모리에 모으고(최대 600프레임), 연결이 끊기거나 취소하면 저장하지 않는다. 한 번에 한 촬영만 받는다.
- `mirrored`가 true이면 스마트폰이 프레임을 좌우로 뒤집어 보낸 것이다. 값은 보낸 프레임과 항상 같다.

### 좌표 저장 파일 (`data/capture/{단어}/{화자코드}_{회차}.npz`)

```
pose (T,33,4) x,y,z,visibility | left_hand (T,21,3) | right_hand (T,21,3) | face (T,478,3)
pose_ok (T,) | hand_ok (T,2) 왼손, 오른손 | face_ok (T,)   # 검출 여부. 0으로 채운 프레임과 구분한다
meta: word, is_question, speaker(이름 대신 s01 같은 코드), fps, img_w, img_h, mirrored, mp_version
```

- meta는 npz의 최상위 키로 저장한다(`np.load(path)["word"]`). 같은 이름의 파일은 덮어쓰지 않고 회차를 올린다. 저장 폴더는 `SIGNLENS_CAPTURE_DIR`로 바꾼다.

- 좌표는 MediaPipe 원본 0~1 값이다. 정규화는 학습과 추론이 같은 전처리 함수로 한다.
- 영상은 저장하지 않는다. 이 파일은 `data/` 아래에 두므로 커밋하지 않는다.

- IMPORTANT: 형식을 바꾸면 이 절과 양쪽 코드를 함께 고치고, 팀에 알려야 한다고 말한다.

## 좌표와 모델

- MediaPipe는 사전학습 모델을 그대로 쓴다. 파인튜닝하지 않는다.
- 현재 버전(1.4.0)에는 `mp.solutions`가 없다. 예전 예제를 따라 하지 말고 `mediapipe.tasks.python.vision`의 Landmarker를 쓴다.
- 전처리 순서: 코를 원점으로 이동 → 어깨너비로 나누기 → 고정 프레임 수로 맞추기. 학습과 추론은 반드시 같은 함수를 쓴다.
- MediaPipe 좌표는 가로와 세로를 각각 0~1로 나눈 값이다. 이미지 너비와 높이를 곱해 비율을 되돌린 다음 정규화한다.
- 점 개수가 서로 다르다.

| 부위      | AI 허브 | MediaPipe | 처리          |
| --------- | ------- | --------- | ------------- |
| 손(한 손) | 21      | 21        | 그대로 대응   |
| 몸        | 25      | 33        | 공통점만 사용 |
| 얼굴      | 70      | 468 이상  | 공통점만 사용 |

- MediaPipe 몸 번호는 코 0, 왼쪽 어깨 11, 오른쪽 어깨 12다. AI 허브의 번호는 OpenPose와 같은 것으로 보이지만 확정되지 않았으니, 대응표를 쓰기 전에 검증한다.
- 왼손과 오른손이 두 데이터에서 같은 쪽을 가리키는지, 전면 카메라의 좌우 반전이 섞이지 않았는지 확인한다.
- 시연 대본의 단어 순서로 인식 결과를 맞추지 않는다. 입력 좌표에서 나온 결과만 내보낸다.
- 촬영은 좌우 반전을 끄고 한다. 시연 화면(`/capture/`)이 반전 없이 보내기 때문이다.
- 손이 검출되지 않은 프레임은 0으로 채우고 끝내지 말고, 검출 여부를 따로 표시한다.
- 인식은 단어별 기준 동작과의 거리(DTW) 비교다(`model/similarity.py`). 소형 Transformer 학습(`model/train_word_recognizer.ipynb`)은 보류했고, 두 방식은 같은 추론 함수(`model/word_recognizer.py`) 뒤에 둔다. 전처리는 `model/preprocess.py` 하나를 학습, 기준 동작 생성, 추론이 같이 쓴다.
- 기준 동작은 `python -m model.build_templates --exclude-speaker s04`로 `data/capture`의 좌표에서 만든다(`models/templates/`, 커밋 금지). 평가용 화자(s04)는 기준 동작과 임계값 결정에 쓰지 않는다. 거리 임계값은 남은 화자를 한 명씩 빼고 맞혀 본 정답 거리 중 가장 먼 값의 1.2배로 정하고, 단어당 기준 동작은 `--max-templates`(기본 6)개로 제한한다. 기준 동작의 앞뒤 대기 프레임은 남기지 않는다(`trim_margin` 0).
- 실제 인식(`SIGNLENS_MOCK=0`)의 흐름: 프레임을 별도 스레드에서 좌표로 바꾼다(`server/extract.py`). 변환이 밀리면 오래된 프레임을 건너뛴다(`SIGNLENS_MAX_PENDING_FRAMES`, 기본 4). 단어 모드는 `word_start`~`word_end` 좌표를 인식한다.
- 대화 모드는 좌표로 손이 내려가거나 어깨너비 대비 `SIGNLENS_REST_SPEED`(기본 0.3/초) 아래로 멈춘 것을 판단한다. `SIGNLENS_SEGMENT=pause`(기본)는 `SIGNLENS_WORD_PAUSE`(기본 0.4초) 이상 쉬면 단어 경계, `SIGNLENS_SENTENCE_PAUSE` 이상이면 문장 끝이다. `window`는 멈춤 없는 동작을 겹치는 창으로 훑고, 기준 동작과 멀면 버린 뒤 같은 단어를 합친다. 이 기본값들은 측정으로 정한 값이 아니다.

### 데이터

- AI 허브 「수어 영상」: 학습은 단어 좌표 39600, 39602, 평가는 39603, 단어 찾기는 라벨 39601을 쓴다.
- 길 찾기와 교통 중심 데이터라 시연 단어가 없을 수 있다. 라벨에서 먼저 찾고, 없는 단어는 팀원이 촬영한 좌표로 채운다.
- 학습과 평가는 화자 기준으로 나눈다. 같은 동작을 5개 각도에서 찍은 데이터라서 무작위로 나누면 평가가 부풀려진다.
- NEVER: 평가용 화자(s04) 1명의 좌표를 학습이나 기준값 조정에 쓰지 말 것.

## 브라우저에서 주의할 점

- 카메라와 마이크는 HTTPS 또는 localhost에서만 열린다. 스마트폰과 태블릿이 노트북의 IP로 접속하면 HTTPS가 필요하다.
- 음성 출력은 태블릿의 확인 버튼 클릭 처리 안에서 시작한다. 사용자 동작이 없으면 브라우저가 막을 수 있다.
- 일부 브라우저는 음성을 외부 서버로 보내 인식한다. 기기 내 인식이 되는지 먼저 시험하고, 시험할 때도 가상의 대본만 말한다.
- 화면 문구는 짧고 쉬운 한국어로 쓴다. 한국어가 익숙하지 않은 농인도 본다. 소리로만 알리는 상태를 만들지 않는다.

## 완료 기준

| 항목        | 기준            | 측정 방법                        |
| ----------- | --------------- | -------------------------------- |
| 단어 정확도 | 80% 이상        | 평가용 팀원이 단어마다 5회       |
| 응답 시간   | 3초 이내        | 단어 모드는 단어 입력 완료부터, 대화 모드는 마지막 동작이 끝난 때부터 문장 표시까지(멈춤 판단 포함) |
| 인식 단어   | 5개 이상        | 시연에 쓸 수 있는 단어 수        |
| 시연 성공   | 5회 중 4회 이상 | 아래 대본 전체를 연속 실행       |
| 영상 저장   | 0건             | 기기와 서버의 저장 폴더 확인     |
| 문장 구분 성공률 | 목표치 없음 | 평가용 화자의 대본 문장에서 단어 경계와 문장 끝이 맞은 비율(측정 항목) |
| WER         | 목표치 없음     | 대본 두 문장의 단어 오류율(측정 항목) |
| 문장 전체 일치율 | 목표치 없음 | 대본 문장 전체가 맞은 비율(측정 항목) |

### 시연 대본

1. 장애인 + 등록 + 방법 + 의문 표정 → "장애인 등록은 어떻게 하나요?" → 직원: "신청서와 장애인진단서 등을 거주지 주민센터에 내시면 됩니다."
2. 서류 + 어디 + 의문 표정 → "서류는 어디에서 받나요?" → 직원: "신청서는 주민센터에 있고, 진단서는 해당 분야 전문의에게 받으시면 됩니다."
3. 일부러 불분명하게 동작 → "다시 표현해 주세요" → 다시 입력해 정상 번역

## 작업 방식

- 2026-12-19 06:00 이후에는 새 기능을 추가하지 않는다. 오류 수정, 측정, 시연 안정화만 한다.
- 작업을 마치면 실행한 명령과 결과를 보여 준다. 실행하지 못한 부분은 못 했다고 밝힌다. 담당자가 결과를 확인한 뒤에 통합한다.
- 측정하지 않은 성능 수치를 코드, 문서, 발표 자료에 쓰지 않는다. 수치에는 측정 인원, 단어 수, 촬영 조건을 함께 적는다.
- 라이브러리나 모델을 추가하면 `docs/licenses.md`에 이름과 라이선스를 적는다.
- AI로 작성한 범위는 `docs/ai-usage.md`에 한 줄씩 남긴다.
- 데이터 출처 표시에는 한국지능정보사회진흥원의 사업 결과임을 넣는다.

## Git 워크플로우

이슈 기반으로 작업하고 `main` 단일 브랜치를 기준으로 한다. 이 절을 바꾸면 `README.md` 3장도 함께 고친다.

1. 이슈 생성: `.github/ISSUE_TEMPLATE/`의 템플릿으로 만들고 이슈 번호를 받는다.
2. 브랜치 생성: 최신 `main`에서 `브랜치타입/#이슈번호-작업내용`으로 만든다.
3. 작업 및 커밋: Claude가 작업 브랜치에 직접 커밋한다. 목적 단위로 나눠 커밋하고, 매번 허락을 묻지 않는다.
4. push: Claude가 자동으로 push한다. Claude는 커밋을 마치면 push한 브랜치 이름과 커밋 목록을 알려 준다.
5. PR: push된 뒤 `main`을 base로 만든다. 담당자가 실행 결과를 확인하고 직접 머지한다.

- NEVER: 머지를 하지 말 것. `gh pr merge`, `main`으로의 `git merge`는 모두 사람이 직접 한다. PR을 만드는 과정에서 자동으로 push되는 것은 허용한다.
- NEVER: `main`에 커밋하지 말 것. 커밋하기 전에 현재 브랜치와 스테이징된 파일을 확인한다.
- YOU MUST: 이슈 번호를 모르면 지어내지 말고 묻는다. 이슈가 없으면 만들 내용을 먼저 제안한다.
- IMPORTANT: 이슈와 PR에도 AI 허브 데이터, 수어 입력 영상, API 키, 사업계획서 내용을 올리지 않는다.

| 작업                | 브랜치      | 커밋 태그  | 이슈 제목    | 이슈 라벨     | PR 제목      |
| ------------------- | ----------- | ---------- | ------------ | ------------- | ------------ |
| 새 기능             | `feat/`     | `feat`     | `[FEAT]`     | `Feature ✨`  | `[FEAT]`     |
| 버그 수정           | `fix/`      | `fix`      | `[BUG]`      | `Fix 🐜`      | `[FIX]`      |
| 기능 변경 없는 개선 | `refactor/` | `refactor` | `[REFACTOR]` | `Refactor 🛠️` | `[REFACTOR]` |
| 문서                | `docs/`     | `docs`     | `[DOCS]`     | `Docs 📃`     | `[DOCS]`     |
| 설정, 의존성        | `chore/`    | `chore`    | `[CHORE]`    | `Chore 🧹`    | `[CHORE]`    |

- 브랜치 예: `feat/#12-speech-caption`. 작업 내용은 영어 소문자와 하이픈으로 쓴다.
- 커밋은 `태그: 설명` 형식이다. 예: `feat: 직원 음성 자막 화면 추가`. 설명은 한국어 한 줄로 쓰고 마침표를 붙이지 않는다. 테스트 코드에는 `test` 태그를 쓴다.
- 커밋 하나에는 목적 하나만 담는다.
- 이슈와 PR 본문은 템플릿의 섹션을 그대로 쓴다. "없으면 제목까지 지워주세요"라고 적힌 섹션은 쓸 내용이 없으면 지운다.
- PR 제목 예: `[FEAT] 직원 음성 인식 및 태블릿 자막 표시 기능 구현`. 본문은 두괄식으로 쓰고 이슈는 `Connected: #이슈번호`로 연결한다.
- PR 체크리스트는 실제로 확인한 항목만 체크한다.

## 기술 스택

- 서버: Python 3.11, FastAPI, uvicorn, WebSocket. `web/`과 `capture/`는 빌드 없는 정적 HTML과 JS이고 FastAPI가 서빙한다.
- 임시 구현은 `SIGNLENS_MOCK=1`(기본값)로 켠다. 실제 구현으로 바꾸면 0으로 끈다.
- 서버 설정은 `.env`(`.env.example` 참고)에서 읽는다. 코드 컨벤션은 아직 없다.

## 실행 명령

저장소 루트에서 실행한다. 아래 명령은 임시 데이터 기준으로 확인했다.

```
pip install -r server/requirements.txt     # 서버 실행
python -m server                           # https://노트북IP:8443/ (태블릿), /capture/ (스마트폰)
pip install -r eval/requirements.txt       # 평가 도구
python eval/smoke.py                       # 대본 2장면과 다시 입력 흐름 확인
python eval/test_conversation.py            # 대화 모드(문장 2개, 다시, 수동 문장 끝, 15초 제한)와 단어 모드 확인
python model/test_word_recognition.py      # 합성 좌표로 기준 동작 생성과 단어 인식 확인
python eval/test_real_word.py              # SIGNLENS_MOCK=0 단어 모드(합성 좌표, 프레임 밀림 처리)
python eval/test_real_conversation.py      # SIGNLENS_MOCK=0 대화 모드(짧은 멈춤, window 방식)
python -m model.build_templates --exclude-speaker s04   # data/capture에서 기준 동작 생성(models/templates/)
python eval/evaluate_real.py --speaker s04              # 평가용 화자 정확도, WER, 응답 시간(촬영 좌표 필요)
python eval/test_confidence.py             # 낮은 인식 확률이 retry로 바뀌는지 확인
node eval/test_confirm.js                  # 확인 버튼 전 음성 없음, 다시 버튼, 다시 표현해 주세요 확인
node eval/test_caption.js                  # 직원 음성 자막 로직 확인(가짜 인식기 사용, 실제 마이크는 쓰지 않음)
```

- 좌표 추출 테스트(Python 3.14, MediaPipe 1.4.0에서 확인): `pip install -r model/requirements.txt pytest` 후 `python -m pytest model`
- 좌표 전용 촬영 테스트: `pip install -r model/requirements.txt pytest httpx` 후 `python -m pytest model server`. 실제 촬영은 `python -m server`를 띄우고 스마트폰에서 `/capture/record.html`을 연다(`models/`에 모델 3개가 있어야 한다). 저장한 파일은 `data/capture/`에 생기며 커밋하지 않는다.
- 사전학습 모델 3개(`hand_landmarker.task`, `pose_landmarker_lite.task`, `face_landmarker.task`)는 `models/`에 직접 내려받는다(커밋 금지). 없으면 실제 모델 테스트 1개만 건너뛴다.
- 대화 모드는 `.env`에 `SIGNLENS_INPUT_MODE=conversation`을 쓰고 `python -m server`로 실행한다. PowerShell에서는 `변수=값 명령` 형식이 되지 않는다.
- 인증서가 없으면 HTTP로 뜬다. 스마트폰 카메라를 쓰려면 README의 HTTPS 절을 따른다.
- AI 허브 학습 명령은 아직 없다. 실제 인식을 켜려면 `pip install -r model/requirements.txt`, `models/`의 모델 3개, `models/templates/`의 기준 동작이 필요하고 `.env`에 `SIGNLENS_MOCK=0`을 넣는다.

## 아직 정하지 않은 것

아래 항목은 임의로 확정하지 말고 담당자에게 묻는다. 정해지면 해당 절에 반영하고 여기서 지운다.

- 코드 컨벤션(스택은 정해졌다)
- 인식 확률 기준값(임시 값 0.7이 `SIGNLENS_CONF_THRESHOLD`에 들어 있다. 측정 전이라 확정이 아니다), 고정 프레임 수(임시 32), 쉬는 시간 기준(`SIGNLENS_REST_SPEED`, `SIGNLENS_WORD_PAUSE`)
