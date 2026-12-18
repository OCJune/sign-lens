# AI 사용 기록

AI로 작성한 범위를 한 줄씩 남긴다.

- 저장소 초기 뼈대(server, model, web, capture, eval의 임시 구현, .gitignore, .env.example): Claude Code로 작성, 담당자 확인 전
- model/landmarks.py, model/test_landmarks.py(이슈 #3 좌표 추출과 단위 테스트): Claude Code로 작성, 담당자 확인 전
- 대화 모드 입력(server/conversation.py, server/main.py, model/recognizer.py, capture/, web/, eval/test_conversation.py, CLAUDE.md, README.md, #15): Claude Code로 작성, 담당자 확인 전
- 문장화 Gemini 호출과 문장 틀 대체(server/sentence.py, server/main.py, server/conversation.py, eval/test_sentence.py, .env.example, #5): Claude Code로 작성, 담당자 확인 전
- 문장화 수정(대화 모드 중복 처리, 시작 때 LLM 준비, JSON 출력 검사, 연속 중복 단어 합치기, 시스템 프롬프트: server/conversation.py, server/sentence.py, server/main.py, eval/test_sentence.py, eval/test_conversation.py, eval/smoke.py, CLAUDE.md, #5): Claude Code로 작성, 담당자 확인 전
- 확인 버튼 음성 출력과 낮은 확률 처리(server/confidence.py, server/main.py, server/conversation.py, web/app.js, eval/test_confidence.py, eval/test_confirm.js, #9): Claude Code로 작성, 담당자 확인 전
- 음성 출력 보강(중복 재생 막기, 한국어 음성 선택, 실패 안내: web/app.js, eval/test_confirm.js, #9): Claude Code로 작성, 담당자 확인 전
- 직원 음성 자막(web/caption.js, web/app.js, web/index.html, eval/test_caption.js, docs/speech-check.md, #4): Claude Code로 작성, 담당자 확인 전
- Gemini 요청 기한 하한과 기본 모델 변경, 단어 모드 음성 출력 중 자막 멈춤(server/sentence.py, web/app.js, eval/test_sentence.py, eval/test_confirm.js, #4): Claude Code로 작성, 담당자 확인 전
- 좌표 전용 촬영 도구(model/capture_store.py, server/record.py, capture/record.html, capture/record.js, 각 테스트, CLAUDE.md, #8): Claude Code로 작성, 담당자 확인 전
- 단어 인식 학습 Colab 노트북(model/train_word_recognizer.ipynb, CLAUDE.md의 Colab 허용 문구, #10): Claude Code로 작성, 합성 좌표로만 로컬 점검했고 실제 AI 허브 데이터와 Colab에서는 실행하지 못함, 담당자 확인 전
- README의 HTTPS 접속 절(핫스팟, 루트 인증서 설치, 문제 해결, #22): Claude Code로 작성, 실기기에서는 확인하지 못함, 담당자 확인 전
- 실제 단어 인식(model/preprocess.py, similarity.py, build_templates.py, live.py, word_recognizer.py, motion.py, windows.py, synth.py, server/extract.py, server/conversation.py의 좌표 기반 멈춤 판단, eval/evaluate_real.py, 각 테스트, CLAUDE.md, #24): Claude Code로 작성. 합성 좌표로만 확인했고 실제 촬영 좌표와 기기에서는 실행하지 못함, 담당자 확인 전
- CLAUDE.md 정리와 docs/protocol.md 분리, README 테스트 명령과 push 문구 수정(#26): Claude Code로 작성, 담당자 확인 전
- 문장화 프롬프트 교체와 응답 검사, need_retry 처리(server/sentence.py, conversation.py, main.py, web/app.js, 각 테스트, CLAUDE.md, #28): Claude Code로 작성. 프롬프트 문구는 담당자가 작성한 것을 그대로 옮김, 담당자 확인 전
- 시연 장면을 지하철역 문의로 바꾼 작업(server/sentence.py의 프롬프트와 문장 틀, model/recognizer.py, model/synth.py, capture/record.js, eval/demo_script.json, 각 테스트, CLAUDE.md, README.md, eval/check_gemini.py, #30): Claude Code로 작성. 담당자가 준 프롬프트 문구를 그대로 옮김, 담당자 확인 전
- 소형 Conformer 인식, 전처리 v2, 비수지 판단, 문장 합성, AI 허브 읽기, 모드 선택(model/preprocess_v2.py, model/conformer.py, model/nms.py, model/synth_sentence.py, model/aihub_reader.py, model/word_recognizer.py, 각 테스트, capture_store, capture/record.*, server/extract.py, server/main.py, server/record.py): Claude Code로 작성, 담당자 확인 전
- 학습 모델 연결과 agree 방식, 기타와 문장 촬영 오인식 수정, 노트북과 라벨 읽기 수정, 연결 확인 테스트, 설정 안내(server/conversation.py, model/word_recognizer.py, model/similarity.py, model/build_templates.py, eval/evaluate_real.py, model/train_sign_model.ipynb, model/aihub_reader.py, eval/test_model_flow.py, .env.example, README.md, CLAUDE.md, #35): Claude Code로 작성. 실제 촬영 좌표와 기기에서는 확인하지 못함, 담당자 확인 전
