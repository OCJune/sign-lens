// 좌표 전용 촬영. 프레임은 메모리에서 JPEG로 만들어 바로 서버로 보낸다.
// 서버는 좌표만 저장한다. 영상과 이미지는 어디에도 저장하지 않는다.
const proto = location.protocol === "https:" ? "wss:" : "ws:";
const ws = new WebSocket(`${proto}//${location.host}/ws/record`);
const $ = (id) => document.getElementById(id);
const cam = $("cam");
const cv = $("cv");
const FPS = 15;
const MAX_BUFFERED = 1_000_000;
const WORDS = ["교통카드", "충전", "방법", "엘리베이터", "어디", "기타"]; // 시연 단어와 기타(학습 클래스 밖 동작). 늘리려면 여기에 추가한다
let timer = null;
let cameraReady = false;
let recording = false;
let sentFrames = 0;
let mirrorOn = false; // 촬영을 시작할 때 정한다

for (const w of WORDS) $("word").add(new Option(w, w));
// 저장해 둔 화자 코드만 기억한다(이름은 쓰지 않는다)
try { $("speaker").value = localStorage.getItem("speaker") || "s01"; } catch (e) { /* 저장소를 못 써도 괜찮다 */ }

function setStatus(state, text) {
  const el = $("status");
  el.dataset.state = state;
  el.textContent = text;
}

// 촬영 중 표시: 카메라가 켜졌는지, 촬영 중인지 항상 글자로 보여 준다
function renderBadge() {
  const el = $("rec");
  el.dataset.on = recording ? "1" : "0";
  if (!cameraReady) el.textContent = "카메라 꺼짐";
  else el.textContent = recording ? "● 촬영 중 · 좌표만 저장해요" : "● 카메라 켜짐 · 촬영하지 않아요";
}

function setRecording(on) {
  recording = on;
  $("start").disabled = on || !cameraReady || ws.readyState !== WebSocket.OPEN;
  $("stop").disabled = !on;
  $("cancel").disabled = !on;
  for (const id of ["word", "text-word", "sentence-type", "speaker", "question", "mirror"]) $(id).disabled = on;
  if (!on) {
    clearInterval(timer);
    timer = null;
  }
  renderBadge();
}

function sendFrame() {
  if (ws.readyState !== WebSocket.OPEN || !cam.videoWidth) return;
  if (ws.bufferedAmount > MAX_BUFFERED) return;
  cv.width = cam.videoWidth;
  cv.height = cam.videoHeight;
  const ctx = cv.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  // 좌우 반전을 켜면 보내는 프레임 자체를 뒤집는다. 저장되는 mirrored 값과 항상 같다.
  if (mirrorOn) ctx.setTransform(-1, 0, 0, 1, cv.width, 0);
  ctx.drawImage(cam, 0, 0);
  cv.toBlob((b) => {
    if (b && recording && ws.readyState === WebSocket.OPEN) {
      ws.send(b);
      sentFrames += 1;
    }
  }, "image/jpeg", 0.8);
}

ws.onopen = () => setRecording(false);
ws.onclose = () => {
  setRecording(false);
  $("start").disabled = true;
  setStatus("error", "서버와 연결이 끊겼어요. 화면을 새로 열어 주세요.");
};

ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.type === "recording") {
    if (m.hands) setStatus("hands", `촬영 중 · 손이 보여요 (${m.frames}장)`);
    else setStatus("nohands", `촬영 중 · 손이 안 보여요 (${m.frames}장)`);
  } else if (m.type === "saved") {
    setRecording(false);
    setStatus("idle", "저장했어요");
    $("saved").textContent = `${m.file} · ${m.frames}장 중 손 ${m.hand_frames}장, 몸 ${m.pose_frames}장, 얼굴 ${m.face_frames}장`;
  } else if (m.type === "error") {
    setRecording(false);
    setStatus("error", m.message);
  }
};

navigator.mediaDevices
  .getUserMedia({ video: { facingMode: "user" }, audio: false })
  .then((stream) => {
    cam.srcObject = stream;
    cameraReady = true;
    setRecording(false);
  })
  .catch(() => {
    setStatus("error", "카메라를 켤 수 없어요. 카메라 권한을 허용해 주세요.");
    renderBadge();
  });
$("mirror").onchange = () => cam.classList.toggle("mirror", $("mirror").checked);
renderBadge();

$("start").onclick = () => {
  if (!cameraReady || ws.readyState !== WebSocket.OPEN) return;
  const speaker = $("speaker").value.trim();
  if (!/^s\d{2,3}$/.test(speaker)) {
    setStatus("error", "화자 코드는 s01처럼 적어 주세요(이름은 쓰지 않아요)");
    return;
  }
  try { localStorage.setItem("speaker", speaker); } catch (e) { /* 무시 */ }
  // 직접 입력한 문장(예: 교통카드+충전+방법)이 있으면 그것을 쓰고, 없으면 목록의 단어를 쓴다. 서버가 형식을 검사한다.
  const typed = $("text-word").value.trim();
  ws.send(JSON.stringify({
    type: "record_start",
    word: typed || $("word").value,
    speaker,
    is_question: $("question").checked,
    mirrored: $("mirror").checked,
    sentence_type: $("sentence-type").value,
  }));
  sentFrames = 0;
  mirrorOn = $("mirror").checked;
  $("saved").textContent = "";
  setStatus("nohands", "촬영 중 · 손을 보여 주세요");
  setRecording(true);
  timer = setInterval(sendFrame, 1000 / FPS);
};

$("stop").onclick = () => {
  clearInterval(timer);
  timer = null;
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "record_stop" }));
    setStatus("idle", "저장하는 중");
  }
  // saved 또는 error 응답이 오면 화면이 풀린다. 응답이 없어도 멈추지 않게 한다.
  setTimeout(() => recording && setRecording(false), 10000);
};

$("cancel").onclick = () => {
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "record_cancel" }));
  setRecording(false);
  setStatus("idle", "취소했어요. 저장하지 않았어요");
};
