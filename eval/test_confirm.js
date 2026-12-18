// #9 확인 버튼 확인: 확인을 누르기 전에는 음성이 나오지 않고, 다시 버튼과 "다시 표현해 주세요"가 동작한다.
// 실행: node eval/test_confirm.js   (저장소 루트에서). 브라우저 없이 web/app.js를 가짜 화면으로 실행한다.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const DEFAULT_VOICES = [{ name: "ko-local", lang: "ko-KR", localService: true }];
const FAIL_TEXT = "음성을 낼 수 없어요. 화면의 문장을 직원에게 보여 주세요";

function load(mode, voices = DEFAULT_VOICES) {
  const els = {};
  const el = (id) => (els[id] ||= { id, hidden: false, disabled: false, textContent: "", dataset: {}, onclick: null });
  const spoken = [];
  const sent = [];
  const order = []; // speak와 cancel이 불린 순서
  let lastUtterance = null;
  let cancels = 0;
  const captionCalls = []; // 자막 start와 stop이 불린 순서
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
    speechSynthesis: {
      speak: (u) => { order.push("speak"); lastUtterance = u; spoken.push(u.text); },
      cancel: () => { order.push("cancel"); cancels++; },
      getVoices: () => voices,
      addEventListener() {},
    },
    SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
    navigator: { userAgent: "test" },
    console: { log() {} },
    setTimeout: () => 0,
    clearTimeout() {},
    window: {},
    // 자막은 이 시험과 무관하므로 아무것도 하지 않는 대역을 쓴다
    createCaption: () => ({
      start() { captionCalls.push("start"); },
      stop() { captionCalls.push("stop"); },
      clear() {},
      checkOnDevice: () => Promise.resolve("unknown"),
    }),
  };
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"), ctx);
  const push = (msg) => socket.onmessage({ data: JSON.stringify(msg) });
  return {
    el, spoken, sent, push, ctx, order, captionCalls,
    lastUtterance: () => lastUtterance,
    cancels: () => cancels,
    count: (type) => sent.filter((m) => m.type === type).length,
    ready: () => new Promise((r) => setImmediate(r)),
  };
}

// 확인 버튼을 누를 수 있는 상태까지 만든다
async function prepared(mode, voices) {
  const t = load(mode, voices);
  await t.ready();
  if (mode === "conversation") {
    t.push({ type: "state", state: "signing", recognizing: true });
    t.push({ type: "utterance", id: 1, status: "ok", words: [{ word: "엘리베이터", confidence: 0.8 }], is_question: true });
    t.push({ type: "sentence", id: 1, sentence: "엘리베이터는 어디에 있나요?", source: "template" });
    t.push({ type: "state", state: "confirming", recognizing: false });
  } else {
    t.push({ type: "word", status: "ok", word: "엘리베이터", confidence: 0.9, is_question: true });
    t.push({ type: "sentence", sentence: "엘리베이터는 어디에 있나요?", source: "template" });
  }
  return t;
}

(async () => {
  // 단어 모드
  {
    const t = load("word");
    await t.ready();
    t.push({ type: "word", status: "ok", word: "엘리베이터", confidence: 0.9, is_question: true });
    t.push({ type: "word", status: "ok", word: "어디", confidence: 0.9, is_question: true });
    t.push({ type: "sentence", sentence: "엘리베이터는 어디에 있나요?", source: "llm" });
    assert.deepStrictEqual(t.spoken, [], "문장이 와도 확인 전에는 음성이 나오면 안 된다");
    assert.strictEqual(t.el("confirm").hidden, false);
    assert.strictEqual(t.el("again").hidden, false);
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.spoken, ["엘리베이터는 어디에 있나요?"]);
    console.log("통과: 단어 모드 - 확인을 누른 뒤에만 음성");

    // 낮은 확률(retry)은 단어를 더하지 않고 안내를 띄운다
    t.push({ type: "word", status: "retry", word: null, confidence: 0.4, is_question: false });
    assert.strictEqual(t.el("notice").textContent, "다시 표현해 주세요");
    assert.strictEqual(t.el("words").textContent, "엘리베이터 + 어디");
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
    t.push({ type: "utterance", id: 1, status: "ok", words: [{ word: "엘리베이터", confidence: 0.8 }], is_question: true });
    t.push({ type: "sentence", id: 1, sentence: "엘리베이터는 어디에 있나요?", source: "template" });
    t.push({ type: "state", state: "confirming", recognizing: false });
    assert.deepStrictEqual(t.spoken, [], "확인 중에도 확인 전에는 음성이 없다");
    assert.strictEqual(t.el("confirm").hidden, false);
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.spoken, ["엘리베이터는 어디에 있나요?"]);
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
  // 연속으로 눌러도 한 번만 재생한다
  for (const mode of ["word", "conversation"]) {
    const t = await prepared(mode);
    t.el("confirm").onclick();
    assert.strictEqual(t.el("confirm").disabled, true, "재생 중에는 버튼을 막는다");
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.spoken, ["엘리베이터는 어디에 있나요?"]);
    assert.strictEqual(t.cancels(), 1);
    if (mode === "conversation") assert.strictEqual(t.count("confirm"), 1, "confirm 신호도 한 번만 나간다");
    console.log(`통과: ${mode === "word" ? "단어" : "대화"} 모드 - 연속으로 눌러도 한 번만 재생`);
  }
  // speak 전에 cancel로 이전 재생을 비운다
  {
    const t = await prepared("word");
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.order, ["cancel", "speak"]);
    console.log("통과: speak 전에 cancel");
  }
  // 한국어 음성 고르기: 기기 안 음성을 먼저, 없으면 다른 한국어 음성
  {
    const t = await prepared("word", [
      { name: "en", lang: "en-US", localService: true },
      { name: "ko-cloud", lang: "ko-KR", localService: false },
      { name: "ko-local", lang: "ko-KR", localService: true },
    ]);
    t.el("confirm").onclick();
    assert.strictEqual(t.lastUtterance().voice.name, "ko-local");
    assert.strictEqual(t.lastUtterance().lang, "ko-KR");
    assert.strictEqual(t.el("notice").textContent, "");
    const c = await prepared("word", [{ name: "ko-cloud", lang: "ko-KR", localService: false }]);
    c.el("confirm").onclick();
    assert.strictEqual(c.lastUtterance().voice.name, "ko-cloud");
    console.log("통과: localService 한국어 음성을 먼저 고름");
  }
  // 한국어 음성이 없으면 안내하고, 그래도 시도하며, 대화 모드의 신호는 그대로 나간다
  {
    const t = await prepared("conversation", [{ name: "en", lang: "en-US", localService: true }]);
    t.el("confirm").onclick();
    assert.strictEqual(t.el("notice").textContent, FAIL_TEXT);
    assert.strictEqual(t.spoken.length, 1, "음성이 없어도 speak는 시도한다");
    assert.strictEqual(t.lastUtterance().voice, undefined);
    assert.strictEqual(t.count("confirm"), 1);
    console.log("통과: 한국어 음성 없음 - 안내, 시도, confirm 신호");
  }
  // 음성 목록이 비어 있으면 브라우저가 고르게 하고 안내도 하지 않는다
  {
    const t = await prepared("word", []);
    t.el("confirm").onclick();
    assert.strictEqual(t.spoken.length, 1);
    assert.strictEqual(t.lastUtterance().voice, undefined);
    assert.strictEqual(t.lastUtterance().lang, "ko-KR");
    assert.strictEqual(t.el("notice").textContent, "");
    console.log("통과: 빈 음성 목록은 오류 없이 동작");
  }
  // 오류가 나면 안내하고 speak_done은 한 번만 보낸다
  {
    const t = await prepared("conversation");
    t.el("confirm").onclick();
    t.lastUtterance().onerror();
    assert.strictEqual(t.el("notice").textContent, FAIL_TEXT);
    assert.strictEqual(t.count("speak_done"), 1);
    t.lastUtterance().onstart();
    t.lastUtterance().onend();
    assert.strictEqual(t.count("speak_done"), 1, "이어서 onend가 와도 늘지 않는다");
    console.log("통과: 오류 안내, speak_done 한 번만");
  }
  // 재생이 끝나면 확인 버튼을 다시 쓸 수 있다
  {
    const t = await prepared("word");
    t.el("confirm").onclick();
    assert.strictEqual(t.el("confirm").disabled, true);
    t.lastUtterance().onstart();
    t.lastUtterance().onend();
    assert.strictEqual(t.el("confirm").disabled, false);
    t.el("confirm").onclick(); // 풀린 뒤에는 다시 재생할 수 있다
    assert.strictEqual(t.spoken.length, 2);
    console.log("통과: onend 뒤 확인 버튼이 풀림");
  }
  // 단어 모드: 음성이 나오는 동안 직원 음성 인식을 멈추고, 끝나면 다시 켠다
  {
    const t = await prepared("word");
    await t.ready(); // 설정을 받아 단어 모드 자막을 켠 뒤
    t.captionCalls.length = 0;
    assert.strictEqual(t.el("listening").textContent, "직원 음성 인식: 켜짐");
    t.el("confirm").onclick();
    assert.deepStrictEqual(t.captionCalls, ["stop"], "확인을 누르면 자막 인식을 멈춘다");
    assert.strictEqual(t.el("listening").textContent, "직원 음성 인식: 멈춤");
    t.lastUtterance().onstart();
    t.lastUtterance().onend();
    assert.deepStrictEqual(t.captionCalls, ["stop", "start"], "재생이 끝나면 다시 켠다");
    assert.strictEqual(t.el("listening").textContent, "직원 음성 인식: 켜짐");
    console.log("통과: 단어 모드 - 음성 출력 중 자막 인식 멈춤, 끝나면 켜짐");
  }
  // 새 문장이 오면 앞의 "다시 표현해 주세요"를 지운다
  {
    const t = await prepared("word");
    t.push({ type: "word", status: "retry", word: null, confidence: 0.4, is_question: false });
    assert.strictEqual(t.el("notice").textContent, "다시 표현해 주세요");
    t.push({ type: "sentence", sentence: "서류는 어디에서 받나요?", source: "template" });
    assert.strictEqual(t.el("notice").textContent, "");
    console.log("통과: sentence를 받으면 안내를 지움");
  }
  // 소리가 시작되지 않고 끝나면 안내하고 speak_done은 한 번만 보낸다
  {
    const t = await prepared("conversation");
    t.el("confirm").onclick();
    t.lastUtterance().onend(); // onstart 없이 끝남
    assert.strictEqual(t.el("notice").textContent, FAIL_TEXT);
    assert.strictEqual(t.count("speak_done"), 1);
    t.lastUtterance().onend();
    assert.strictEqual(t.count("speak_done"), 1);
    console.log("통과: onstart 없이 onend - 안내, speak_done 한 번");
  }
  // 소리가 시작된 뒤 끝나면 안내하지 않는다
  {
    const t = await prepared("conversation");
    t.el("confirm").onclick();
    t.lastUtterance().onstart();
    t.lastUtterance().onend();
    assert.strictEqual(t.el("notice").textContent, "");
    assert.strictEqual(t.count("speak_done"), 1);
    console.log("통과: onstart 뒤 onend - 안내 없음");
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
  console.log("19개 확인 완료");
})().catch((e) => { console.error(e); process.exit(1); });
