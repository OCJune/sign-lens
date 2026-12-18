// 프레임은 메모리에서 JPEG로 만들어 바로 전송한다. 파일로 저장하지 않는다.
const proto = location.protocol === "https:" ? "wss:" : "ws:";
const ws = new WebSocket(`${proto}//${location.host}/ws/capture`);
const cam = document.getElementById("cam");
const cv = document.getElementById("cv");
const FPS = 15;
const MAX_BUFFERED = 1_000_000; // 전송이 밀리면 프레임을 건너뛴다
let timer = null;
let cameraReady = false;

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
  // 서버 응답이 오지 않아도 화면이 멈추지 않게 한다
  if (state === "thinking") thinkingTimer = setTimeout(() => setState("idle"), 5000);
}

ws.onmessage = (e) => {
  setState("idle");
  const r = JSON.parse(e.data);
  setResult(r.status === "ok" ? r.word : "다시 표현해 주세요");
};

ws.onclose = () => {
  stopSending();
  setState("idle");
  document.getElementById("start").disabled = true;
  document.getElementById("end").disabled = true;
  setResult("서버와 연결이 끊겼어요. 화면을 새로 열어 주세요.");
};

navigator.mediaDevices
  .getUserMedia({ video: { facingMode: "user" }, audio: false })
  .then((stream) => {
    cam.srcObject = stream;
    cameraReady = true;
  })
  .catch(() => setResult("카메라를 켤 수 없어요. 카메라 권한을 허용해 주세요."));

function sendFrame() {
  if (ws.readyState !== WebSocket.OPEN || !cam.videoWidth) return;
  if (ws.bufferedAmount > MAX_BUFFERED) return;
  cv.width = cam.videoWidth;
  cv.height = cam.videoHeight;
  cv.getContext("2d").drawImage(cam, 0, 0);
  cv.toBlob((b) => b && ws.readyState === WebSocket.OPEN && ws.send(b), "image/jpeg", 0.7);
}

function stopSending() {
  clearInterval(timer);
  timer = null;
}

document.getElementById("start").onclick = () => {
  if (!cameraReady || ws.readyState !== WebSocket.OPEN) return;
  document.getElementById("start").disabled = true;
  document.getElementById("end").disabled = false;
  ws.send(JSON.stringify({ type: "word_start" }));
  setState("recording");
  timer = setInterval(sendFrame, 1000 / FPS);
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
