const proto = location.protocol === "https:" ? "wss:" : "ws:";
const $ = (id) => document.getElementById(id);
let words = [];
let isQuestion = false;
let sentence = "";

function reset() {
  words = [];
  isQuestion = false;
  sentence = "";
  $("words").textContent = "";
  $("notice").textContent = "";
  $("sentence").textContent = "";
  $("confirm").hidden = true;
  $("again").hidden = true;
}

const events = new WebSocket(`${proto}//${location.host}/ws/events`);
events.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.type === "word") {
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
    $("sentence").textContent = sentence;
    $("confirm").hidden = false;
    $("again").hidden = false;
  }
};

$("done").onclick = () => {
  if (words.length === 0) return;
  fetch("/api/sentence", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ words, is_question: isQuestion }),
  });
};

// 음성은 확인 버튼 클릭 안에서만 낸다. 다른 경로로 자동 재생하지 않는다.
$("confirm").onclick = () => {
  const u = new SpeechSynthesisUtterance(sentence);
  u.lang = "ko-KR";
  speechSynthesis.speak(u);
};
$("again").onclick = reset;

// 임시 입력: 스마트폰 없이 같은 통로(/ws/capture)로 단어 구간을 보낸다.
fetch("/api/config").then((r) => r.json()).then((cfg) => {
  if (!cfg.mock) return;
  $("mock").hidden = false;
  const cap = new WebSocket(`${proto}//${location.host}/ws/capture`);
  const send = (extra) => {
    cap.send(JSON.stringify({ type: "word_start" }));
    cap.send(JSON.stringify({ type: "word_end", ...extra }));
  };
  $("mock-word").onclick = () => send({});
  $("mock-retry").onclick = () => send({ mock_retry: true });
});
