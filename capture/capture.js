// 프레임은 메모리에서 JPEG로 만들어 바로 전송한다. 파일로 저장하지 않는다.
const proto = location.protocol === "https:" ? "wss:" : "ws:";
const ws = new WebSocket(`${proto}//${location.host}/ws/capture`);
const cam = document.getElementById("cam");
const cv = document.getElementById("cv");
let timer = null;

ws.onmessage = (e) => {
  const r = JSON.parse(e.data);
  document.getElementById("result").textContent =
    r.status === "ok" ? r.word : "다시 표현해 주세요";
};

navigator.mediaDevices
  .getUserMedia({ video: { facingMode: "user" }, audio: false })
  .then((stream) => { cam.srcObject = stream; });

document.getElementById("start").onclick = () => {
  document.getElementById("start").disabled = true;
  document.getElementById("end").disabled = false;
  ws.send(JSON.stringify({ type: "word_start" }));
  timer = setInterval(() => {
    cv.width = cam.videoWidth;
    cv.height = cam.videoHeight;
    cv.getContext("2d").drawImage(cam, 0, 0);
    cv.toBlob((b) => b && ws.send(b), "image/jpeg", 0.7);
  }, 1000 / 15);
};

document.getElementById("end").onclick = () => {
  clearInterval(timer);
  ws.send(JSON.stringify({ type: "word_end" }));
  document.getElementById("start").disabled = false;
  document.getElementById("end").disabled = true;
};
