const proto = location.protocol === "https:" ? "wss:" : "ws:";
const $ = (id) => document.getElementById(id);
let words = [];
let isQuestion = false;
let sentence = "";
let mode = "word"; // word | conversation (서버 설정에서 받는다)
let convState = "idle";
const CONV_LABELS = {
  idle: "대화를 시작해 주세요",
  signing: "수어를 보고 있어요",
  confirming: "맞는지 확인해 주세요",
  speaking: "직원에게 말하고 있어요",
  reply: "직원이 말하고 있어요",
};

function reset() {
  caption.clear();
  words = [];
  isQuestion = false;
  sentence = "";
  $("words").textContent = "";
  $("notice").textContent = "";
  $("sentence").textContent = "";
  $("confirm").hidden = true;
  $("again").hidden = true;
}

// 직원 음성 자막. 음성과 인식 결과는 화면에만 쓰고 서버로 보내지 않는다.
const caption = createCaption({
  Recognition: window.SpeechRecognition || window.webkitSpeechRecognition,
  onRender: (done, interim) => {
    $("caption-final").textContent = done.text;
    $("caption-interim").textContent = interim.text;
  },
  onStatus: (text) => {
    $("caption-status").textContent = text;
    // 마이크 거부나 오류로 인식이 멈췄다. 표시만 바꾸고 staffListening 값은 그대로 둔다.
    $("listening").textContent = "직원 음성 인식: 멈춤";
  },
});
const ON_DEVICE_TEXT = {
  available: "기기 내 음성 인식을 쓰고 있어요",
  downloadable: "기기 내 음성 인식 모델을 내려받으면 쓸 수 있어요. 지금은 외부 서버로 인식해요. 가상의 대본만 말해 주세요",
  downloading: "기기 내 음성 인식 모델을 내려받는 중이에요. 지금은 외부 서버로 인식해요. 가상의 대본만 말해 주세요",
  unavailable: "기기 내 인식이 안 돼요. 외부 서버로 인식하니 가상의 대본만 말해 주세요",
  unknown: "기기 내 인식 여부를 알 수 없어요. 가상의 대본만 말해 주세요",
  unsupported: "이 브라우저는 음성 인식을 지원하지 않아요. Chrome을 써 주세요",
};
caption.checkOnDevice().then((result) => {
  console.log("[자막] 기기 내 인식 확인 결과:", result, navigator.userAgent);
  $("caption-status").textContent = ON_DEVICE_TEXT[result] || ON_DEVICE_TEXT.unknown;
});

const events = new WebSocket(`${proto}//${location.host}/ws/events`);
const signal = (type) => events.readyState === WebSocket.OPEN && events.send(JSON.stringify({ type }));

// 직원 음성 인식이 연결되면 이 값을 보고 켜고 끈다. 음성 출력 중에는 반드시 멈춘다.
let staffListening = false;
function setStaffListening(on) {
  staffListening = on;
  if (on) caption.start();
  else caption.stop(); // 음성 출력 중에는 스피커 소리가 자막으로 잡히지 않게 끈다
  $("listening").textContent = on ? "직원 음성 인식: 켜짐" : "직원 음성 인식: 멈춤";
}

function renderConv() {
  $("state").textContent = CONV_LABELS[convState];
  $("conv-start").hidden = convState !== "idle";
  $("conv-end").hidden = convState === "idle";
  $("confirm").hidden = convState !== "confirming";
  $("again").hidden = convState !== "confirming";
  $("reply-done").hidden = convState !== "reply";
  $("done").hidden = true;
  setStaffListening(convState === "idle" || convState === "signing" || convState === "reply");
}

events.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.type === "state") {
    mode = "conversation";
    // 대화 모드. 수어 중으로 돌아올 때(다시, 답변 끝, 대화 시작) 이전 문장을 지운다.
    if (msg.state === "signing" && convState !== "signing") reset();
    if (msg.state === "reply" && convState !== "reply") caption.clear(); // 직원 답변은 새 자막으로 시작한다
    convState = msg.state;
    $("rec").dataset.on = msg.recognizing ? "1" : "0";
    $("rec").textContent = msg.recognizing ? "● 촬영 중 · 수어를 보고 있어요" : "● 수어를 보지 않아요";
    renderConv();
  } else if (msg.type === "utterance") {
    if (msg.status === "ok") {
      $("notice").textContent = "";
      $("words").textContent = msg.words.map((w) => w.word).join(" + ");
    } else {
      $("words").textContent = "";
      $("notice").textContent = "다시 표현해 주세요";
    }
  } else if (msg.type === "word") {
    if (msg.status === "ok") {
      words.push(msg.word);
      isQuestion = isQuestion || msg.is_question;
      $("notice").textContent = "";
      $("words").textContent = words.join(" + ");
    } else {
      $("notice").textContent = "다시 표현해 주세요";
    }
  } else if (msg.type === "sentence") {
    sentence = msg.sentence;
    $("notice").textContent = ""; // 새 문장이 오면 앞의 "다시 표현해 주세요"를 지운다
    $("sentence").textContent = sentence;
    if (mode === "word") {
      $("confirm").hidden = false;
      $("again").hidden = false;
    }
  }
};

$("done").onclick = () => {
  if (words.length === 0) return;
  fetch("/api/sentence", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ words, is_question: isQuestion }),
  })
    .then((res) => res.json())
    .then((res) => {
      // 문장을 만들 수 없다는 답이면 단어를 비우고 처음부터 다시 입력받는다
      if (res.status === "retry") {
        reset();
        $("notice").textContent = "다시 표현해 주세요";
      }
    })
    .catch(() => {});
};

// 음성 목록에서 한국어 음성을 고른다. 기기 안에서 내는 음성(localService)을 먼저 쓴다.
const SPEECH_FAIL = "음성을 낼 수 없어요. 화면의 문장을 직원에게 보여 주세요";
let koVoice = null; // 고른 한국어 음성. 없으면 브라우저가 고르게 둔다
let hasVoices = false; // 음성 목록이 비어 있지 않은가
function pickVoice() {
  const list = speechSynthesis.getVoices() || [];
  hasVoices = list.length > 0;
  const ko = list.filter((v) => String(v.lang || "").toLowerCase().startsWith("ko"));
  koVoice = ko.find((v) => v.localService) || ko[0] || null;
}
if (typeof speechSynthesis !== "undefined") {
  pickVoice();
  speechSynthesis.addEventListener("voiceschanged", pickVoice); // 목록은 나중에 채워질 수 있다
}

// 음성은 확인 버튼 클릭 안에서만 낸다. 다른 경로로 자동 재생하지 않는다.
let speaking = false; // 재생 중이면 다시 눌러도 아무것도 하지 않는다
$("confirm").onclick = () => {
  if (!sentence) return; // 읽을 문장이 없으면 음성을 내지 않는다
  if (speaking) return;
  speaking = true;
  $("confirm").disabled = true;
  setStaffListening(false); // 스피커 소리가 자막으로 잡히지 않게 한다. 두 모드 모두 멈춘다
  if (mode === "conversation") signal("confirm"); // 서버가 수어 인식을 멈춘다
  // 끝남, 오류, 15초 중 먼저 오는 것으로 재생 중 상태를 한 번만 푼다
  let done = false;
  let timer = 0;
  const finish = (failed) => {
    if (done) return;
    done = true;
    clearTimeout(timer);
    speaking = false;
    $("confirm").disabled = false;
    if (failed) $("notice").textContent = SPEECH_FAIL;
    if (mode === "conversation") signal("speak_done");
    else setStaffListening(true); // 단어 모드는 재생이 끝나면 다시 켠다
  };
  if (typeof speechSynthesis === "undefined") return finish(true);
  const u = new SpeechSynthesisUtterance(sentence);
  u.lang = "ko-KR";
  if (koVoice) u.voice = koVoice;
  else if (hasVoices) $("notice").textContent = SPEECH_FAIL; // 한국어 음성이 없다. 그래도 시도한다
  let started = false; // 소리가 실제로 시작됐는가
  u.onstart = () => { started = true; };
  u.onend = () => finish(!started); // 시작 없이 끝났다면 소리가 나지 않은 것이다
  u.onerror = () => finish(true);
  timer = setTimeout(() => finish(false), 15000); // 음성 종료 신호가 오지 않아도 화면이 멈추지 않게 한다
  speechSynthesis.cancel(); // 이전 재생을 비운다
  speechSynthesis.speak(u);
};
$("again").onclick = () => {
  if (mode === "conversation") signal("again");
  else reset();
};
$("conv-start").onclick = () => signal("conversation_start");
$("conv-end").onclick = () => signal("conversation_end");
$("reply-done").onclick = () => signal("reply_done");

// 임시 입력: 스마트폰 없이 같은 통로(/ws/capture)로 단어 구간을 보낸다.
fetch("/api/config").then((r) => r.json()).then((cfg) => {
  if (cfg.mode !== "conversation") setStaffListening(true); // 단어 모드는 항상 켠다
  if (cfg.mode === "conversation") {
    mode = "conversation";
    $("conv-head").hidden = false;
    $("done").hidden = true;
    renderConv();
  }
  if (!cfg.mock) return;
  const conversation = mode === "conversation";
  $(conversation ? "mock-conv" : "mock").hidden = false;
  const cap = new WebSocket(`${proto}//${location.host}/ws/capture`);
  const send = (extra) => {
    cap.send(JSON.stringify({ type: "word_start" }));
    // 영상이 아닌 더미 바이트를 프레임 대신 보낸다. 프레임이 없으면 서버가 다시 입력을 요청한다.
    for (let i = 0; i < 5; i++) cap.send(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]));
    cap.send(JSON.stringify({ type: "word_end", ...extra }));
  };
  $("mock-word").onclick = () => send({});
  $("mock-retry").onclick = () => send({ mock_retry: true });
  // 대화 모드: 영상이 아닌 더미 바이트를 프레임 대신 보낸다
  const cs = (m) => cap.send(JSON.stringify(m));
  $("mock-frames").onclick = () => { for (let i = 0; i < 5; i++) cap.send(new Uint8Array([0xff, 0xd8, 0xff, 0xd9])); };
  $("mock-down").onclick = () => cs({ type: "mock_hands_down" });
  $("mock-conv-retry").onclick = () => cs({ type: "sentence_end", mock_retry: true });
});
