// #4 자막 확인: 인식 중/확정 구분, 자동 재시작, 끄기, 기기 내 인식 확인, 오류 안내.
// 실행: node eval/test_caption.js   (저장소 루트에서). 실제 마이크와 브라우저는 쓰지 않는다.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const { createCaption } = require("../web/caption.js");

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function fakeRecognition(available) {
  const instances = [];
  class Fake {
    constructor() {
      this.started = false;
      this.aborted = false;
      instances.push(this);
    }
    start() { this.started = true; }
    abort() { this.aborted = true; }
  }
  if (available !== undefined) Fake.available = async () => available;
  return { Fake, instances };
}

const result = (list, resultIndex = 0) => ({
  resultIndex,
  results: list.map(([transcript, isFinal]) => Object.assign([{ transcript }], { isFinal })),
});

function setup(available) {
  const { Fake, instances } = fakeRecognition(available);
  const view = { done: null, interim: null, status: null };
  const cap = createCaption({
    Recognition: Fake,
    onRender: (d, i) => { view.done = d; view.interim = i; },
    onStatus: (t) => { view.status = t; },
  });
  return { cap, view, instances };
}

(async () => {
  // 1. 인식 중인 글은 final:false, 확정된 글은 final:true로 구분한다
  {
    const { cap, view, instances } = setup();
    cap.start();
    await wait(5);
    const r = instances[0];
    assert(r.started && r.lang === "ko-KR" && r.continuous && r.interimResults);
    r.onresult(result([["신청서와 장애인진단서 등을", false]]));
    assert.deepStrictEqual(view.interim, { text: "신청서와 장애인진단서 등을", final: false });
    assert.deepStrictEqual(view.done, { text: "", final: true });
    r.onresult(result([["신청서와 장애인진단서 등을 거주지 주민센터에 내시면 됩니다", true]]));
    assert.deepStrictEqual(view.done, { text: "신청서와 장애인진단서 등을 거주지 주민센터에 내시면 됩니다", final: true });
    assert.strictEqual(view.interim.text, "");
    console.log("통과: 인식 중과 확정 구분");
  }
  // 2. 확정된 글은 최근 3덩어리만 남고, clear가 지운다
  {
    const { cap, view, instances } = setup();
    cap.start();
    await wait(5);
    const r = instances[0];
    const acc = [];
    ["하나", "둘", "셋", "넷"].forEach((t, i) => {
      acc.push([t, true]); // 실제 이벤트는 결과 목록을 누적해서 준다
      r.onresult(result(acc, i));
    });
    assert.strictEqual(view.done.text, "둘 셋 넷");
    cap.clear();
    assert.strictEqual(view.done.text, "");
    console.log("통과: 최근 글만 유지, clear");
  }
  // 3. 인식이 저절로 끝나면 켜져 있는 동안 다시 켠다
  {
    const { cap, instances } = setup();
    cap.start();
    await wait(5);
    instances[0].onend();
    await wait(400);
    assert.strictEqual(instances.length, 2);
    assert(instances[1].started);
    console.log("통과: 자동 재시작");
  }
  // 4. stop(음성 출력 중)은 인식을 끄고 다시 켜지 않는다
  {
    const { cap, instances } = setup();
    cap.start();
    await wait(5);
    const first = instances[0];
    cap.stop();
    assert(first.aborted && !cap.isOn());
    await wait(400);
    assert.strictEqual(instances.length, 1);
    console.log("통과: stop 뒤 재시작 안 함");
  }
  // 5. 기기 내 인식 확인: available이면 processLocally를 켠다. 아니면 켜지 않는다
  {
    const a = setup("available");
    assert.strictEqual(await a.cap.checkOnDevice(), "available");
    a.cap.start();
    await wait(5);
    assert.strictEqual(a.instances[0].processLocally, true);
    const b = setup("unavailable");
    assert.strictEqual(await b.cap.checkOnDevice(), "unavailable");
    b.cap.start();
    await wait(5);
    assert.strictEqual(b.instances[0].processLocally, undefined);
    const c = setup(); // available 함수가 없는 브라우저
    assert.strictEqual(await c.cap.checkOnDevice(), "unknown");
    console.log("통과: 기기 내 인식 확인");
  }
  // 6. 오류와 미지원은 화면 글로 알린다
  {
    const { cap, view, instances } = setup();
    cap.start();
    await wait(5);
    instances[0].onerror({ error: "not-allowed" });
    assert.strictEqual(view.status, "마이크를 허용해 주세요");
    assert(!cap.isOn());
    const none = { status: null };
    const unsupported = createCaption({ Recognition: undefined, onRender() {}, onStatus: (t) => { none.status = t; } });
    assert.strictEqual(await unsupported.checkOnDevice(), "unsupported");
    unsupported.start();
    await wait(5);
    assert(none.status.includes("지원하지 않아요"));
    console.log("통과: 오류 안내");
  }
  // 7. 마이크 거부 오류 뒤 화면의 "직원 음성 인식" 문구가 멈춤으로 바뀐다 (web/app.js 연결)
  {
    const els = {};
    const el = (id) => (els[id] ||= { id, hidden: false, disabled: false, textContent: "", dataset: {}, onclick: null });
    const { Fake, instances } = fakeRecognition();
    class FakeWS { constructor() { this.readyState = 1; } send() {} }
    FakeWS.OPEN = 1;
    const ctx = {
      document: { getElementById: el },
      location: { protocol: "https:", host: "test" },
      WebSocket: FakeWS,
      fetch: () => Promise.resolve({ json: () => Promise.resolve({ mock: false, mode: "word" }) }),
      navigator: { userAgent: "test" },
      console: { log() {} },
      setTimeout,
      clearTimeout,
      window: { SpeechRecognition: Fake },
    };
    vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/caption.js"), "utf8"), ctx);
    vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"), ctx);
    await wait(30);
    assert.strictEqual(el("listening").textContent, "직원 음성 인식: 켜짐");
    assert.strictEqual(instances.length, 1, "단어 모드는 인식을 시작한다");
    instances[0].onerror({ error: "not-allowed" });
    assert.strictEqual(el("caption-status").textContent, "마이크를 허용해 주세요");
    assert.strictEqual(el("listening").textContent, "직원 음성 인식: 멈춤");
    console.log("통과: 마이크 거부 뒤 직원 음성 인식 문구가 멈춤");
  }
  console.log("7개 확인 완료");
})().catch((e) => { console.error(e); process.exit(1); });
