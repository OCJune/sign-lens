// 프레임은 메모리에서 JPEG로 만들어 바로 전송한다. 파일로 저장하지 않는다.
const proto = location.protocol === "https:" ? "wss:" : "ws:";
const ws = new WebSocket(`${proto}//${location.host}/ws/capture`);
const cam = document.getElementById("cam");
const cv = document.getElementById("cv");
const FPS = 15;
const MAX_BUFFERED = 1_000_000; // 전송이 밀리면 프레임을 건너뛴다
let timer = null;
let cameraReady = false;
let mode = "word"; // word | conversation (서버 설정에서 받는다)
let convState = "idle";
const $ = (id) => document.getElementById(id);
const CONV_LABELS = {
  idle: "대화를 시작해 주세요",
  signing: "수어를 보고 있어요",
  confirming: "맞는지 확인해 주세요",
  speaking: "직원에게 말하고 있어요",
  reply: "직원이 말하고 있어요",
};

// 촬영 중 표시: 카메라가 켜져 있는지, 수어를 보고 있는지 항상 글자로 보여 준다
function renderBadge() {
  const el = $("rec");
  const on = timer !== null;
  el.dataset.on = on ? "1" : "0";
  if (!cameraReady) el.textContent = "카메라 꺼짐";
  else if (mode === "conversation") el.textContent = on ? "● 촬영 중 · 수어를 보고 있어요" : "● 카메라 켜짐 · 수어를 보지 않아요";
  else el.textContent = on ? "● 촬영 중" : "● 카메라 켜짐";
}

function renderConv() {
  const el = $("status");
  el.dataset.state = convState === "signing" ? "recording" : "idle";
  el.textContent = CONV_LABELS[convState];
  $("conv-start").disabled = convState !== "idle";
  $("conv-end").disabled = convState === "idle";
  $("sentence-end").disabled = convState !== "signing";
  // 수어를 볼 때만 프레임을 보낸다. 확인과 음성 출력 중에는 보내지 않는다.
  if (convState === "signing" && cameraReady) startSending();
  else stopSending();
}

fetch("/api/config").then((r) => r.json()).then((cfg) => {
  if (cfg.mode !== "conversation") return;
  mode = "conversation";
  $("word-ui").hidden = true;
  $("conv-ui").hidden = false;
  renderConv();
});

function setResult(text) {
  document.getElementById("result").textContent = text;
}

const LABELS = { idle: "대기 중", recording: "촬영 중", thinking: "인식 중" };
let thinkingTimer = null;

function setState(state) {
  clearTimeout(thinkingTimer);
  const el = document.getElementById("status");
  el.dataset.state = state;
  el.textContent = LABELS[state];
  renderBadge();
  // 서버 응답이 오지 않아도 화면이 멈추지 않게 한다
  if (state === "thinking") thinkingTimer = setTimeout(() => setState("idle"), 5000);
}

ws.onmessage = (e) => {
  const r = JSON.parse(e.data);
  if (r.type === "state") {
    mode = "conversation";
    convState = r.state;
    renderConv();
    renderBadge();
  } else if (r.type === "utterance") {
    setResult(r.status === "ok" ? r.words.map((w) => w.word).join(" + ") : "다시 표현해 주세요");
  } else if (!r.type) {
    // 단어 모드 결과
    setState("idle");
    setResult(r.status === "ok" ? r.word : "다시 표현해 주세요");
  }
};

ws.onclose = () => {
  stopSending();
  setState("idle");
  document.getElementById("start").disabled = true;
  document.getElementById("end").disabled = true;
  for (const id of ["conv-start", "conv-end", "sentence-end"]) $(id).disabled = true;
  renderBadge();
  setResult("서버와 연결이 끊겼어요. 화면을 새로 열어 주세요.");
};

navigator.mediaDevices
  .getUserMedia({ video: { facingMode: "user" }, audio: false })
  .then((stream) => {
    cam.srcObject = stream;
    cameraReady = true;
    if (mode === "conversation") renderConv();
    renderBadge();
  })
  .catch(() => {
    setResult("카메라를 켤 수 없어요. 카메라 권한을 허용해 주세요.");
    renderBadge();
  });
renderBadge();

function sendFrame() {
  if (ws.readyState !== WebSocket.OPEN || !cam.videoWidth) return;
  if (ws.bufferedAmount > MAX_BUFFERED) return;
  cv.width = cam.videoWidth;
  cv.height = cam.videoHeight;
  cv.getContext("2d").drawImage(cam, 0, 0);
  cv.toBlob((b) => b && ws.readyState === WebSocket.OPEN && ws.send(b), "image/jpeg", 0.7);
}

function startSending() {
  if (timer === null) timer = setInterval(sendFrame, 1000 / FPS);
  renderBadge();
}

function stopSending() {
  clearInterval(timer);
  timer = null;
  renderBadge();
}

const sendSignal = (type) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type }));
$("conv-start").onclick = () => sendSignal("conversation_start");
$("conv-end").onclick = () => sendSignal("conversation_end");
$("sentence-end").onclick = () => sendSignal("sentence_end"); // 자동 구분이 안 될 때 누른다

document.getElementById("start").onclick = () => {
  if (!cameraReady || ws.readyState !== WebSocket.OPEN) return;
  document.getElementById("start").disabled = true;
  document.getElementById("end").disabled = false;
  ws.send(JSON.stringify({ type: "word_start" }));
  setState("recording");
  startSending();
};

document.getElementById("end").onclick = () => {
  stopSending();
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "word_end" }));
    setState("thinking");
  }
  document.getElementById("start").disabled = false;
  document.getElementById("end").disabled = true;
};
