# 통신과 저장 형식

CLAUDE.md의 "모듈 사이의 데이터 형식"에 있는 핵심 JSON 예시의 상세다. WebSocket 신호, 좌표 전용 촬영 통로, 좌표 저장 파일(npz)을 다룰 때 읽는다. 형식을 바꾸면 이 문서와 CLAUDE.md, 양쪽 코드를 함께 고치고 팀에 알린다.

## 스마트폰 → 서버 영상 전송 (`/ws/capture`)

- 바이너리 메시지 1개가 JPEG 프레임 1장이다. 캔버스에서 약 15fps로 만들고 `MediaRecorder`는 쓰지 않는다.
- 단어 모드: 텍스트 메시지는 `{"type": "word_start"}`와 `{"type": "word_end"}`다. 두 신호 사이의 프레임이 한 단어 구간이다.
- 대화 모드(`SIGNLENS_INPUT_MODE=conversation`): `conversation_start`, `conversation_end`, 자동 구분이 실패할 때 사람이 누르는 `sentence_end`를 보낸다. 프레임은 대화 중 계속 보내고, 서버는 `signing` 상태의 프레임만 쓴다.
- 서버는 프레임을 메모리에서 좌표로 바꾼 뒤 바로 버리고, 단어 모드에서는 `word_end`에 단어 인식 결과 형식으로 응답한다.
- 단어 모드에서 태블릿은 `/ws/events`로 `{"type": "word", ...인식 결과}`와 `{"type": "sentence", ...문장}`을 받는다. LLM이 `need_retry`를 true로 답하면 `POST /api/sentence`는 단어 retry(`status: "retry"`)를 돌려주고 `word` 이벤트로 알린다. 대화 모드는 `sentence` 대신 같은 `id`의 `utterance` retry를 보내고 `signing`에 남는다.
- 대화 모드에서 태블릿과 스마트폰은 `{"type": "state", "state": "idle|signing|confirming|speaking|reply", "recognizing": bool}`, `utterance`, `sentence`를 받는다. 태블릿은 `/ws/events`로 `conversation_start`, `conversation_end`, `confirm`, `speak_done`, `again`, `reply_done`을 서버에 보낸다.
- `SIGNLENS_MOCK=1`일 때만 `word_end`와 `sentence_end`에 `"mock_retry": true`를 넣어 다시 입력 상황을 만들 수 있다. 대화 모드에서는 `{"type": "mock_hands_down"}`으로 "손이 내려감"을 흉내 낸다.

## 대화 모드 상태와 신호

```
대기(idle) → 수어 중(signing) → 문장 확인 중(confirming) → [확인] 음성 출력(speaking) → 직원 답변(reply) → 수어 중
                                         └ [다시] → 수어 중
```

- `conversation_start`로 대기에서 수어 중이 되고, `conversation_end`는 어느 상태에서든 대기로 돌린다.
- 수어 중에만 프레임을 인식에 쓴다. 문장 확인 중, 음성 출력 중, 직원 답변 중에는 서버가 프레임을 버린다. 확인 버튼으로 뻗는 손이 수어로 인식되면 안 된다.
- 음성 출력 중에는 직원 음성 인식도 멈춘다. 스피커 소리가 자막으로 잡히면 안 된다.
- 한 문장이 `SIGNLENS_MAX_SENTENCE`초(기본 15)를 넘으면 끊고 `retry`를 보낸다.
- 임시 인식기(`SIGNLENS_MOCK=1`)는 프레임 수만 센다. 실제 인식(`SIGNLENS_MOCK=0`)은 프레임을 좌표로 바꾼 뒤 바로 버리고, 좌표는 지금 인식 중인 단어 구간(대화 모드의 `window` 방식은 현재 문장) 동안만 메모리에 둔다.
- 촬영 중 표시는 스마트폰과 태블릿에 항상 보인다. 카메라가 켜졌는지와 수어를 보고 있는지를 글자로 알린다.

## 좌표 전용 촬영 (`/ws/record`, 화면은 `/capture/record.html`)

- 스마트폰 → 서버 텍스트: `{"type": "record_start", "word", "speaker"(s01 형식), "is_question", "mirrored"}`, `{"type": "record_stop"}`, `{"type": "record_cancel"}`. 사이의 바이너리 메시지는 JPEG 프레임 1장이다.
- 서버 → 스마트폰: `{"type": "recording", "frames", "hands"}`(5프레임마다), `{"type": "saved", "file", "frames", "hand_frames", "pose_frames", "face_frames"}`, `{"type": "error", "message"}`.
- 서버는 프레임을 메모리에서 좌표로 바꾸고 바로 버린다. 저장하는 것은 좌표 npz뿐이다. 촬영 중에만 좌표를 메모리에 모으고(최대 600프레임), 연결이 끊기거나 취소하면 저장하지 않는다. 한 번에 한 촬영만 받는다.
- `mirrored`가 true이면 스마트폰이 프레임을 좌우로 뒤집어 보낸 것이다. 값은 보낸 프레임과 항상 같다.

## 좌표 저장 파일 (`data/capture/{단어}/{화자코드}_{회차}.npz`)

```
pose (T,33,4) x,y,z,visibility | left_hand (T,21,3) | right_hand (T,21,3) | face (T,478,3)
pose_ok (T,) | hand_ok (T,2) 왼손, 오른손 | face_ok (T,)   # 검출 여부. 0으로 채운 프레임과 구분한다
meta: word, is_question, speaker(이름 대신 s01 같은 코드), fps, img_w, img_h, mirrored, mp_version
```

- meta는 npz의 최상위 키로 저장한다(`np.load(path)["word"]`). 같은 이름의 파일은 덮어쓰지 않고 회차를 올린다. 저장 폴더는 `SIGNLENS_CAPTURE_DIR`로 바꾼다.
- 좌표는 MediaPipe 원본 0~1 값이다. 정규화는 학습과 추론이 같은 전처리 함수로 한다.
- 영상은 저장하지 않는다. 이 파일은 `data/` 아래에 두므로 커밋하지 않는다.
