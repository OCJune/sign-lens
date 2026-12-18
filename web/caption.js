// 직원 음성 → 태블릿 자막. 브라우저 음성 인식(Web Speech API)을 쓴다.
// 자막 한 조각의 형식은 CLAUDE.md의 { text, final }이다. final이 false이면 인식 중인 글이다.
// 음성과 인식 결과는 서버나 LLM으로 보내지 않는다. 화면에만 표시한다.
const LANG = "ko-KR";
const KEEP_FINALS = 3; // 확정된 글은 최근 몇 덩어리만 남긴다

function createCaption({ Recognition, onRender, onStatus }) {
  let finals = [];
  let interim = "";
  let rec = null;
  let wanted = false; // 켜야 하는 상태. 인식이 저절로 끝나면 이 값을 보고 다시 켠다.
  let restartTimer = null;
  let localOnly = false;
  let ready = Promise.resolve();

  const render = () => onRender({ text: finals.join(" "), final: true }, { text: interim, final: false });

  function clear() {
    finals = [];
    interim = "";
    render();
  }

  function handle(event) {
    interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const text = event.results[i][0].transcript.trim();
      if (event.results[i].isFinal) {
        if (text) finals = [...finals, text].slice(-KEEP_FINALS);
      } else {
        interim += (interim ? " " : "") + text;
      }
    }
    render();
  }

  function build() {
    const r = new Recognition();
    r.lang = LANG;
    r.continuous = true;
    r.interimResults = true;
    if (localOnly) r.processLocally = true;
    r.onresult = handle;
    r.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return;
      wanted = false;
      onStatus(
        e.error === "not-allowed" || e.error === "service-not-allowed"
          ? "마이크를 허용해 주세요"
          : "음성 인식에 문제가 생겼어요 (" + e.error + ")"
      );
    };
    r.onend = () => {
      if (rec === r) rec = null;
      interim = "";
      render();
      if (!wanted) return;
      clearTimeout(restartTimer);
      restartTimer = setTimeout(start, 300); // 조용하면 브라우저가 끝내므로 다시 켠다
    };
    return r;
  }

  function start() {
    wanted = true;
    // 기기 내 인식 확인이 끝난 뒤에 연다. 확인 전에 열면 외부 서버 방식으로 열릴 수 있다.
    ready.then(() => wanted && open());
  }

  function open() {
    if (!Recognition) return onStatus("이 브라우저는 음성 인식을 지원하지 않아요. Chrome을 써 주세요");
    if (rec) return; // 이미 켜져 있다
    rec = build();
    try {
      rec.start();
    } catch (e) {
      rec = null;
      return;
    }
  }

  function stop() {
    wanted = false;
    clearTimeout(restartTimer);
    interim = "";
    if (rec) {
      const current = rec;
      rec = null;
      current.onend = null; // 끄는 중에는 다시 켜지 않는다
      try {
        current.abort();
      } catch (e) {}
    }
    render();
  }

  // 기기 내 인식이 되는지 확인한다. 되면 그 방식만 쓴다.
  // 결과: "available" | "downloadable" | "downloading" | "unavailable" | "unknown"(확인 방법 없음)
  function checkOnDevice() {
    const check = (async () => {
      if (!Recognition) return "unsupported";
      if (typeof Recognition.available !== "function") return "unknown";
      try {
        const result = await Recognition.available({ langs: [LANG], processLocally: true });
        localOnly = result === "available";
        return result;
      } catch (e) {
        return "unknown";
      }
    })();
    ready = check.then(() => {});
    return check;
  }

  return { start, stop, clear, checkOnDevice, isOn: () => wanted };
}

if (typeof module !== "undefined") module.exports = { createCaption };
