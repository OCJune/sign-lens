// #9 확인 버튼 확인: 확인을 누르기 전에는 음성이 나오지 않고, 다시 버튼과 "다시 표현해 주세요"가 동작한다.
// 실행: node eval/test_confirm.js   (저장소 루트에서). 브라우저 없이 web/app.js를 가짜 화면으로 실행한다.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

function load(mode) {
  const els = {};
  const el = (id) => (els[id] ||= { id, hidden: false, textContent: "", dataset: {}, onclick: null });
  const spoken = [];
  const sent = [];
  let socket;
  class FakeWS {
    constructor() { socket = this; this.readyState = 1; }
    send(m) { sent.push(JSON.parse(m)); }
  }
  FakeWS.OPEN = 1;
  const ctx = {
    document: { getElementById: el },
    location: { protocol: "https:", host: "test" },
    WebSocket: FakeWS,
    fetch: (url) => Promise.resolve({ json: () => Promise.resolve({ mock: false, mode }) }),
    speechSynthesis: { speak: (u) => spoken.push(u.text) },
    SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
    navigator: { userAgent: "test" },
    console: { log() {} },
    setTimeout: () => 0,
    window: {},
    // 자막은 이 시험과 무관하므로 아무것도 하지 않는 대역을 쓴다
    createCaption: () => ({ start() {}, stop() {}, clear() {}, checkOnDevice: () => Promise.resolve("unknown") }),
  };
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"), ctx);
  const push = (msg) => socket.onmessage({ data: JSON.stringify(msg) });
  return { el, spoken, sent, push, ctx, ready: () => new Promise((r) => setImmediate(r)) };
}

(async () => {
  // 단어 모드
  {
    const t = load("word");
    await t.ready();
    t.push({ type: "word", status: "ok", word: "서류", confidence: 0.9, is_question: true });
    t.push({ type: "word", status: "ok", word: "어디", confidence: 0.9, is_question: true });
    t.push({ type: "sentence", sentence: "서류는 어디에서 받나요?", source: "llm" });
    assert.deepStrictEqual(t.spoken, [], "문장이 와도 확인 전에는 음성이 나오면 안 된다");
    assert.strictEqual(t.el("confirm").hidden, false);
    assert.strictEqual(t.el("again").hidden, false);
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.spoken, ["서류는 어디에서 받나요?"]);
    console.log("통과: 단어 모드 - 확인을 누른 뒤에만 음성");

    // 낮은 확률(retry)은 단어를 더하지 않고 안내를 띄운다
    t.push({ type: "word", status: "retry", word: null, confidence: 0.4, is_question: false });
    assert.strictEqual(t.el("notice").textContent, "다시 표현해 주세요");
    assert.strictEqual(t.el("words").textContent, "서류 + 어디");
    console.log("통과: 낮은 확률은 추측하지 않고 안내");

    // 다시 버튼: 입력을 지우고 확인 버튼을 숨긴다
    t.el("again").onclick();
    assert.strictEqual(t.el("words").textContent, "");
    assert.strictEqual(t.el("sentence").textContent, "");
    assert.strictEqual(t.el("confirm").hidden, true);
    assert.strictEqual(t.spoken.length, 1);
    console.log("통과: 다시 버튼으로 재입력");
  }
  // 문장이 없을 때 확인을 눌러도 음성이 나오지 않는다
  {
    const t = load("word");
    await t.ready();
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.spoken, []);
    console.log("통과: 빈 문장은 음성 없음");
  }
  // 대화 모드
  {
    const t = load("conversation");
    await t.ready();
    t.push({ type: "state", state: "signing", recognizing: true });
    t.push({ type: "utterance", id: 1, status: "ok", words: [{ word: "서류", confidence: 0.8 }], is_question: true });
    t.push({ type: "sentence", id: 1, sentence: "서류는 어디에서 받나요?", source: "template" });
    t.push({ type: "state", state: "confirming", recognizing: false });
    assert.deepStrictEqual(t.spoken, [], "확인 중에도 확인 전에는 음성이 없다");
    assert.strictEqual(t.el("confirm").hidden, false);
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.spoken, ["서류는 어디에서 받나요?"]);
    assert(t.sent.some((m) => m.type === "confirm"));
    console.log("통과: 대화 모드 - 확인 뒤에만 음성, confirm 신호");

    t.push({ type: "state", state: "confirming", recognizing: false });
    t.el("again").onclick();
    assert(t.sent.some((m) => m.type === "again"));
    assert.strictEqual(t.spoken.length, 1);
    t.push({ type: "utterance", id: 2, status: "retry", words: [], is_question: false });
    assert.strictEqual(t.el("notice").textContent, "다시 표현해 주세요");
    assert.strictEqual(t.el("words").textContent, "");
    console.log("통과: 대화 모드 - 다시, 낮은 확률 안내");
  }
  // 음성 출력은 확인 버튼 처리 안에만 있다
  {
    const src = fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8");
    assert.strictEqual((src.match(/speechSynthesis\.speak\(/g) || []).length, 1, "speak 호출은 한 곳뿐이어야 한다");
    const start = src.indexOf('$("confirm").onclick');
    const end = src.indexOf('$("again").onclick');
    const at = src.indexOf("speechSynthesis.speak(");
    assert(start < at && at < end, "speak는 확인 버튼 클릭 처리 안에 있어야 한다");
    console.log("통과: 자동 재생 경로 없음");
  }
  console.log("7개 확인 완료");
})().catch((e) => { console.error(e); process.exit(1); });
