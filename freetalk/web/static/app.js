"use strict";

/* ================================================================ helpers */

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const view = $("#view");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ICON_PLAY = '<svg viewBox="0 0 12 12"><path d="M2 1l9 5-9 5z"/></svg>';
// UI language: Korean in the English edition (Korean speakers learning English),
// English in the Korean edition (foreigners learning Korean). The edition is fixed per program.
let LANG = "ko";
const L = (ko, en) => (LANG === "en" ? en : ko);
const LEVELS = [["beginner", "초급", "Beginner"], ["intermediate", "중급", "Intermediate"], ["advanced", "고급", "Advanced"]];
const levelTxt = (k) => { const l = LEVELS.find((x) => x[0] === k); return l ? L(l[1], l[2]) : (k || ""); };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

async function api(path, opts = {}) {
  const res = await fetch(path, {
    method: opts.method || "GET",
    headers: opts.body ? { "Content-Type": "application/json" } : {},
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return res.headers.get("content-type")?.includes("json") ? res.json() : res;
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 2400);
}

function fmtTime(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  return `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
}

function fmtDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  const hm = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  return L(`${d.getMonth() + 1}월 ${d.getDate()}일 ${hm}`, `${MONTHS[d.getMonth()]} ${d.getDate()} ${hm}`);
}

const prefs = (() => {
  const defaults = { showAi: true, showMe: true };
  try { return { ...defaults, ...JSON.parse(localStorage.getItem("freetalk.prefs") || "{}") }; } catch { return defaults; }
})();
function savePrefs() { try { localStorage.setItem("freetalk.prefs", JSON.stringify(prefs)); } catch { /* storage blocked */ } }

/* ================================================================ live connection */

const store = { status: { status: "loading", message: "" }, options: null, mode: "free", custom: "", level: null };
const listeners = new Set();
let unmount = null;

let disconnected = false;

function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === "status") setStatus(msg);
    listeners.forEach((fn) => fn(msg));
  };
  ws.onopen = () => {
    if (disconnected) { disconnected = false; route(); }  // reload the view after the server came back
  };
  ws.onclose = () => {
    disconnected = true;
    setStatus({ status: "error", message: L("앱 서버와 연결이 끊겼어요. 다시 연결하는 중…", "Lost the connection to the app. Reconnecting…"), language: store.status.language });
    setTimeout(connect, 1500);
  };
}

const STATUS_TXT = {
  loading: (m) => m || L("불러오는 중", "Loading"),
  ready: () => L("준비됨", "Ready"),
  talking: () => L("대화 중", "In conversation"),
  analyzing: () => L("피드백 만드는 중", "Preparing feedback"),
  error: (m) => m || L("오류", "Error"),
};

const NAV_TXT = { home: ["대화하기", "Talk"], history: ["기록", "History"], settings: ["설정", "Settings"] };
function applyLang(language) {
  const next = language === "ko" ? "en" : "ko";
  if (next === LANG) return false;
  LANG = next;
  document.documentElement.lang = LANG;
  document.title = L("FreeTalk", "FreeTalk Korean");
  $$("nav a").forEach((a) => {
    const t = NAV_TXT[a.dataset.nav];
    const node = [...a.childNodes].find((n) => n.nodeType === Node.TEXT_NODE);
    if (t && node) node.textContent = L(t[0], t[1]);
  });
  return true;
}

function setStatus(s) {
  store.status = s;
  if (s.language && applyLang(s.language) && !location.hash.startsWith("#/talk")) setTimeout(route);
  const pill = $("#status-pill");
  pill.dataset.s = s.status;
  $(".txt", pill).textContent = (STATUS_TXT[s.status] || (() => s.status))(s.message);
  pill.title = s.message || "";
  $(".app").classList.toggle("locked", s.status === "talking");
  if (s.status === "talking" && !location.hash.startsWith("#/talk")) location.hash = "#/talk";
}

async function getOptions(force = false) {
  if (!store.options || force) store.options = await api("/api/options");
  return store.options;
}

/* ================================================================ router */

const routes = { home: viewHome, talk: viewTalk, report: viewReport, history: viewHistory, settings: viewSettings };

async function route() {
  if (unmount) { unmount(); unmount = null; }
  const [, name = "home", arg] = location.hash.replace(/^#/, "").split("/");
  $$("nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === (name === "report" ? "history" : name)));
  view.scrollTop = 0;
  try {
    await (routes[name] || viewHome)(arg ? decodeURIComponent(arg) : undefined);
  } catch (e) {
    view.innerHTML = `<div class="page"><div class="banner bad">${esc(e.message)}</div></div>`;
  }
}

function onMessage(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/* ================================================================ home */

function sessionRow(s) {
  const m = s.metrics || {};
  const chips = s.analyzed
    ? [
        m.error_free_ratio_pct != null && `<span class="chip ${m.error_free_ratio_pct >= 70 ? "ok" : m.error_free_ratio_pct >= 40 ? "warn" : "bad"}">${L("정확도", "Accuracy")} ${m.error_free_ratio_pct}%</span>`,
        s.language === "ko" ? m.spm != null && `<span class="chip">${m.spm} ${L("음절/분", "syl/min")}</span>`
          : m.wpm != null && `<span class="chip">${m.wpm} WPM</span>`,
        m.fillers_per_100 != null && `<span class="chip">${L("필러", "Fillers")} ${m.fillers_per_100}/100</span>`,
      ].filter(Boolean).join("")
    : `<span class="chip warn">${L("분석 전", "Not analyzed")}</span>`;

  return `<a class="card session-row" href="#/report/${esc(s.id)}">
    <div><b>${esc(s.topic_label || s.topic)}</b>
      <div class="meta">${fmtDate(s.started_at)} · ${s.exam ? `${L("시험 모드", "Test mode")}${s.exam_score != null ? ` · ${L("예상", "est.")} ${s.exam_score}` : ""}` : esc(levelTxt(s.level))} · ${fmtTime(s.duration_s)}${s.input && s.input !== "microphone" ? L(" · 테스트 입력", " · test input") : ""}</div></div>
    <div class="chips">${chips}</div>
    ${s.overall ? `<div class="overall">${esc(s.overall)}</div>` : ""}
  </a>`;
}

async function viewHome() {
  const [opts, sessions] = await Promise.all([getOptions(), api("/api/sessions")]);
  store.level = store.level || opts.settings.level || "intermediate";
  const korean = store.status.language === "ko";
  const modes = korean
    ? [{ id: "free", label: "Free talk", desc: "Chat in Korean about your day and interests. Type a topic to start with it." }]
    : opts.modes;
  if (!modes.some((m) => m.id === store.mode)) store.mode = "free";
  const modeCard = (m) => `<div class="topic mode ${store.mode === m.id ? "on" : ""}" data-id="${m.id}" role="button" tabindex="0">
      <b>${esc(m.label)}</b><span>${esc(m.desc)}</span>
      ${m.id === "free" ? `<input type="text" id="custom" placeholder="${L("주제 (선택) 예: my favorite food", "Topic (optional), e.g. Korean food")}" value="${esc(store.custom)}">` : `<span class="badge">${L("시험 모드", "Test mode")}</span>`}
    </div>`;
  view.innerHTML = `<div class="page">
    <div class="page-head"><div>
      <h1>${L("무엇을 연습할까요?", "What would you like to practice?")}</h1>
      <p>${L("자유 대화는 AI가 먼저 말을 걸고, 시험 모드는 실제 시험처럼 시험관 질문과 준비·답변 시간에 맞춰 말해요. 중간에는 평가하지 않고, 끝나면 피드백과 예상 점수를 정리해 드려요.",
             "The AI starts the conversation in Korean. Nothing is graded while you talk; when you finish, you get feedback in English on grammar, natural expressions and fluency.")}</p>
    </div></div>
    <div id="banner"></div>
    <div class="grid topics modes">${modes.map(modeCard).join("")}</div>
    <div class="section card start-bar">
      <div class="opts" id="level-opts"><span class="muted">${L("난이도", "Level")}</span>
        <div class="seg" id="level">${LEVELS.map(([k]) => `<button data-v="${k}" class="${store.level === k ? "on" : ""}">${levelTxt(k)}</button>`).join("")}</div>
      </div>
      <div class="row"><span class="muted small">${L("헤드셋을 쓰세요", "Use a headset")}</span><button class="btn primary big" id="start">${L("대화 시작", "Start talking")}</button></div>
    </div>
    <div class="section">
      <div class="row" style="justify-content:space-between;margin-bottom:12px"><h2>${L("최근 대화", "Recent conversations")}</h2>${sessions.length ? `<a href="#/history" class="muted small">${L("전체 보기", "See all")}</a>` : ""}</div>
      <div class="grid sessions">${sessions.slice(0, 4).map(sessionRow).join("") || `<div class="card empty">${L("아직 대화 기록이 없어요.", "No conversations yet.")}</div>`}</div>
    </div>
  </div>`;

  const syncMode = () => {
    $$(".topic").forEach((x) => x.classList.toggle("on", x.dataset.id === store.mode));
    $("#level-opts").style.visibility = store.mode === "free" ? "visible" : "hidden";
    $("#start").textContent = store.mode === "free" ? L("대화 시작", "Start talking") : L("시험 시작", "Start the test");
  };
  $$(".topic").forEach((el) => el.addEventListener("click", () => { store.mode = el.dataset.id; syncMode(); }));
  $("#custom").addEventListener("click", (e) => { store.mode = "free"; syncMode(); e.stopPropagation(); });
  $("#custom").addEventListener("input", (e) => { store.custom = e.target.value; });
  $$("#level button").forEach((b) => b.addEventListener("click", () => {
    store.level = b.dataset.v;
    $$("#level button").forEach((x) => x.classList.toggle("on", x === b));
  }));

  const refresh = () => {
    const s = store.status.status;
    $("#start").disabled = s !== "ready";
    const banner = $("#banner");
    if (s === "loading") banner.innerHTML = `<div class="banner">${L("준비 중이에요", "Getting ready")}: ${esc(store.status.message)}</div>`;
    else if (s === "error") banner.innerHTML = `<div class="banner bad">${esc(store.status.message)}</div>`;
    else if (s === "analyzing") banner.innerHTML = `<div class="banner">${L("이전 대화의 피드백을 만드는 중이에요.", "Preparing feedback for your last conversation.")}</div>`;
    else banner.innerHTML = "";
  };
  refresh();
  syncMode();
  const off = onMessage((m) => { if (m.type === "status") refresh(); });
  unmount = off;

  $("#start").addEventListener("click", async () => {
    $("#start").disabled = true;
    try {
      await api("/api/settings", { method: "PUT", body: { level: store.level } });
      await api("/api/session/start", { method: "POST", body: { mode: store.mode, topic: store.mode === "free" ? store.custom : "", level: store.level } });
      location.hash = "#/talk";
    } catch (e) {
      toast(e.message);
      refresh();
    }
  });
}

/* ================================================================ talk */

const STATE_TXT = {
  starting: [["준비 중이에요", "AI가 곧 말을 걸어요"], ["Getting ready", "The AI will start talking soon"]],
  listening: [["듣고 있어요", "편하게 말해 보세요"], ["Listening", "Go ahead, take your time"]],
  user_speaking: [["듣고 있어요", ""], ["Listening", ""]],
  endpointing: [["듣고 있어요", "천천히 이어서 말해도 돼요"], ["Listening", "Take your time to finish"]],
  responding: [["생각 중", ""], ["Thinking", ""]],
  ai_speaking: [["AI가 말하는 중", "언제든 끼어들어도 돼요"], ["AI is speaking", "You can cut in any time"]],
  ducking: [["AI가 말하는 중", "듣고 있어요…"], ["AI is speaking", "Listening…"]],
  examiner: [["시험관이 말하는 중", "잘 듣고 질문에 답하세요"], ["The examiner is speaking", "Listen and answer the question"]],
  exam_prep: [["준비하세요", "아직 말하지 않아도 돼요"], ["Prepare", "You don't need to speak yet"]],
  exam_answer: [["답변하세요", "말을 멈추면 다음 질문으로 넘어가요"], ["Answer now", "Stop talking to move on"]],
};

async function viewTalk() {
  const st = store.status.status;
  if (st !== "talking" && st !== "analyzing") { location.hash = "#/home"; return; }

  view.innerHTML = `<div class="talk">
    <section class="talk-main">
      <div class="talk-top">
        <div><div class="title" id="talk-title">${L("대화", "Conversation")}</div><div class="timer" id="timer">00:00</div></div>
      </div>
      <div class="stage" id="stage">
        <div class="orb-wrap" id="orb" data-s="starting"><div class="orb-ring"></div><div class="orb"></div></div>
        <div class="state-label" id="state-label"></div>
        <div class="state-sub" id="state-sub"></div>
        <div class="exam-panel" id="exam" hidden>
          <div class="exam-head"><span id="exam-part"></span><span id="exam-num" class="muted"></span></div>
          <div class="exam-clock" id="exam-clock"><span id="exam-phase"></span><b id="exam-left"></b></div>
          <div class="exam-bar"><i id="exam-bar"></i></div>
          <div class="exam-card" id="exam-card" hidden><div class="exam-card-title" id="exam-card-title"></div><div id="exam-card-text"></div></div>
        </div>
      </div>
      <div class="talk-bottom"><button class="btn big" id="end">${L("대화 끝내기", "End conversation")}</button></div>
      <div class="hint-line">${L("끝내면 녹음을 다시 들으며 문법·표현·유창성 피드백을 만들어요.", "When you finish, the recording is checked for grammar, expressions and fluency.")}</div>
    </section>
    <aside class="captions">
      <div class="captions-head"><h3>${L("대화 내용", "Transcript")}</h3>
        <div class="toggles">
          <label><input type="checkbox" id="show-ai" ${prefs.showAi ? "checked" : ""}>${L("AI 자막", "AI captions")}</label>
          <label><input type="checkbox" id="show-me" ${prefs.showMe ? "checked" : ""}>${L("내 말", "My words")}</label>
        </div>
      </div>
      <div class="feed" id="feed"></div>
    </aside>
  </div>`;

  const feed = $("#feed");
  const orb = $("#orb");
  const orbBall = $(".orb", orb);
  let state = "starting";
  let startedAt = null;
  let aiBubble = null;
  let lastMe = null;
  const chunks = new Map();
  let timer = null;

  const setState = (s) => {
    state = s;
    orb.dataset.s = s;
    const [label, sub] = STATE_TXT[s] ? STATE_TXT[s][LANG === "en" ? 1 : 0] : [s, ""];
    $("#state-label").textContent = label;
    $("#state-sub").textContent = sub;
    if (!["listening", "user_speaking", "endpointing"].includes(s)) orbBall.style.transform = "";
  };
  setState("starting");
  $("#talk-title").textContent = store.status.topic_label || L("대화", "Conversation");

  const scroll = () => { feed.scrollTop = feed.scrollHeight; };
  const applyVisibility = () => {
    $$(".bubble.ai", feed).forEach((b) => b.classList.toggle("hidden-text", !prefs.showAi));
    $$(".bubble.me", feed).forEach((b) => b.classList.toggle("hidden-text", !prefs.showMe));
  };
  const bubble = (who, text = "", tag = "") => {
    const el = document.createElement("div");
    el.className = `bubble ${who}`;
    el.innerHTML = `<span class="txt">${esc(text)}</span>${tag ? `<span class="tag">${esc(tag)}</span>` : ""}`;
    feed.appendChild(el);
    applyVisibility();
    scroll();
    return el;
  };
  const note = (text) => {
    const el = document.createElement("div");
    el.className = "note";
    el.textContent = text;
    feed.appendChild(el);
    scroll();
  };

  $("#show-ai").addEventListener("change", (e) => { prefs.showAi = e.target.checked; savePrefs(); applyVisibility(); });
  $("#show-me").addEventListener("change", (e) => { prefs.showMe = e.target.checked; savePrefs(); applyVisibility(); });

  const startTimer = () => {
    startedAt = Date.now();
    timer = setInterval(() => { $("#timer").textContent = fmtTime((Date.now() - startedAt) / 1000); }, 500);
  };

  const showAnalyzing = () => {
    clearInterval(timer);
    $("#end").remove();
    $(".hint-line").remove();
    $("#stage").outerHTML = `<div class="analyzing" id="analyzing">
      <div class="spinner"></div><h2>${L("피드백을 만드는 중이에요", "Preparing your feedback")}</h2>
      <p class="muted">${L("녹음을 다시 듣고 문법, 표현, 유창성을 분석하고 있어요. 보통 1~3분 걸려요.", "Listening to the recording again and checking grammar, expressions and fluency. This usually takes 1-3 minutes.")}</p>
      <ul class="steps" id="steps"></ul></div>`;
  };

  let exam = false;
  let countdown = null;
  const clock = (phase, seconds) => {
    clearInterval(countdown);
    $("#exam-clock").dataset.phase = phase;
    $("#exam-phase").textContent = phase === "prep" ? "준비 시간" : phase === "answer" ? "답변 시간" : "";
    if (!seconds) { $("#exam-left").textContent = ""; $("#exam-bar").style.width = "0"; return; }
    const end = Date.now() + seconds * 1000;
    const tick = () => {
      const left = Math.max(0, (end - Date.now()) / 1000);
      $("#exam-left").textContent = `${Math.ceil(left)}${L("초", " s")}`;
      $("#exam-bar").style.width = `${(100 * left) / seconds}%`;
      if (left <= 0) clearInterval(countdown);
    };
    tick();
    countdown = setInterval(tick, 200);
  };
  const examEvent = (ev) => {
    switch (ev.type) {
      case "exam_start":
        exam = true;
        $("#exam").hidden = false;
        $("#end").textContent = "시험 끝내기";
        $(".hint-line").textContent = "끝나면 녹음을 다시 들으며 시험 기준 예상 점수와 피드백을 만들어요.";
        break;
      case "exam_step":
        $("#exam-part").textContent = ev.part || "";
        $("#exam-num").textContent = ev.number ? `질문 ${ev.number} / ${ev.total}` : "";
        $("#exam-card").hidden = !ev.show;
        $("#exam-card-title").textContent = ev.show_title || "";
        $("#exam-card-text").textContent = ev.show || "";
        clock("", 0);
        break;
      case "exam_prep": clock("prep", ev.seconds); setState("exam_prep"); break;
      case "exam_answer": clock("answer", ev.seconds); setState("exam_answer"); break;
      case "exam_answer_end": clock("", 0); break;
      case "exam_no_answer": note("답변이 없어 다음 질문으로 넘어갔어요"); break;
      case "exam_done": clock("", 0); $("#exam-part").textContent = "시험 끝"; $("#exam-num").textContent = ""; break;
    }
  };

  const handle = (m) => {
    if (m.type === "level") {
      if (["listening", "user_speaking", "endpointing"].includes(state)) orbBall.style.transform = `scale(${1 + m.v * 0.45})`;
      return;
    }
    if (m.type === "status") {
      if (m.status === "analyzing" && !$("#analyzing")) showAnalyzing();
      if (m.status === "ready" && !$("#analyzing")) location.hash = "#/home";
      return;
    }
    if (m.type === "analysis") {
      const steps = $("#steps");
      if (!steps) return;
      $$("li", steps).forEach((li) => li.classList.remove("last"));
      steps.insertAdjacentHTML("beforeend", `<li class="last">${esc(m.message)}</li>`);
      return;
    }
    if (m.type === "analysis_done") { location.hash = `#/report/${m.session}`; return; }
    if (m.type === "analysis_failed") {
      const a = $("#analyzing");
      if (a) a.innerHTML = `<h2>${L("피드백을 만들지 못했어요", "Could not create the feedback")}</h2><p class="muted">${esc(m.message)}</p>
        <a class="btn" href="#/report/${esc(m.session)}">${L("대화 기록 보기", "View the conversation")}</a>`;
      return;
    }
    if (m.type === "session_failed") {
      clearInterval(timer);
      $("#stage").innerHTML = `<div class="banner bad">${L("대화를 진행할 수 없어요", "The conversation could not continue")}: ${esc(m.message)}</div><a class="btn" href="#/home">${L("처음으로", "Back to start")}</a>`;
      return;
    }
    if (m.type !== "engine") return;
    const ev = m.ev;
    if (!startedAt && ev.type !== "session_end") startTimer();  // session_start may precede this view
    switch (ev.type) {
      case "state": if (!(exam && ev.state === "listening")) setState(exam && ev.state === "ai_speaking" ? "examiner" : ev.state); break;
      case "user_turn_end": lastMe = bubble("me", ev.text); aiBubble = null; break;
      case "user_continued": if (lastMe) { lastMe.remove(); lastMe = null; } break;
      case "ai_chunk": chunks.set(ev.chunk, ev.text); break;
      case "ai_speech_start": {
        const tag = ev.kind === "user" ? L(`응답 ${(ev.voice_to_voice_ms / 1000).toFixed(1)}초`, `reply ${(ev.voice_to_voice_ms / 1000).toFixed(1)} s`) : "";
        aiBubble = bubble("ai", "", tag);
        break;
      }
      case "ai_chunk_playing": {
        if (!aiBubble) aiBubble = bubble("ai");
        const txt = $(".txt", aiBubble);
        txt.textContent = (txt.textContent + " " + (chunks.get(ev.chunk) || "")).trim();
        scroll();
        break;
      }
      case "barge_in":
        if (aiBubble) { $(".txt", aiBubble).textContent = ev.heard; aiBubble.classList.add("cut"); }
        aiBubble = null;
        break;
      case "backchannel": if (ev.text) note(L(`맞장구 "${ev.text}"`, `Backchannel "${ev.text}"`)); break;
      case "ai_speech_end": aiBubble = null; break;
      case "error": note(`${L("오류", "Error")}: ${ev.message}`); break;
      default: if (ev.type.startsWith("exam_")) examEvent(ev);
    }
  };

  const off = onMessage(handle);
  unmount = () => { off(); clearInterval(timer); clearInterval(countdown); };

  $("#end").addEventListener("click", async (e) => {
    e.target.disabled = true;
    e.target.textContent = L("마무리하는 중…", "Finishing…");
    try { await api("/api/session/stop", { method: "POST" }); } catch (err) { toast(err.message); }
  });

  if (store.status.status === "analyzing") showAnalyzing();
  else if (store.status.message === "") setState("listening");
}

/* ================================================================ report */

const ERROR_TYPES = {
  verb_tense: "시제", verb_form: "동사 형태", subject_verb_agreement: "주어-동사 수일치", article: "관사",
  preposition: "전치사", plural: "단수/복수", word_order: "어순", word_choice: "단어 선택", collocation: "어울리는 표현",
  missing_word: "빠진 단어", extra_word: "불필요한 단어", pronoun: "대명사", question_form: "의문문 형태",
  negation: "부정문", comparative: "비교급", mispronounced: "발음", other: "기타",
};
const ERROR_TYPES_EN = {
  particle: "Particle", conjugation: "Verb/adjective ending", speech_level: "Politeness level", honorific: "Honorifics",
  verb_tense: "Tense", connective: "Connecting ending", word_order: "Word order", word_choice: "Word choice",
  collocation: "Natural word combination", missing_word: "Missing word", extra_word: "Unnecessary word",
  counter: "Counter / number", negation: "Negation", question_form: "Question form", mispronounced: "Pronunciation",
  other: "Other",
};
const errorType = (t) => (LANG === "en" ? ERROR_TYPES_EN[t] : ERROR_TYPES[t]) || esc(t);

const METRICS = [
  { k: "error_free_ratio_pct", src: "accuracy", label: "오류 없는 문장", unit: "%", better: "up", desc: "문법 오류가 없었던 발화 비율" },
  { k: "errors_per_100_words", src: "accuracy", label: "100단어당 오류", unit: "개", better: "down", desc: "낮을수록 좋아요" },
  { k: "wpm", src: "fluency", label: "말 속도", unit: "WPM", better: "up", desc: "분당 단어 수 (쉼 포함)" },
  { k: "mean_length_of_run", src: "fluency", label: "한 번에 이어 말한 단어", unit: "단어", better: "up", desc: "쉬지 않고 이어 말한 평균" },
  { k: "fillers_per_100", src: "fluency", label: "필러", unit: "/100단어", better: "down", desc: "um, uh 같은 말" },
  { k: "long_pauses", src: "fluency", label: "1초 넘게 멈춤", unit: "회", better: "down", desc: "말이 막혀 길게 멈춘 횟수" },
  { k: "clear_ratio_pct", src: "pronunciation", label: "발음이 또렷한 단어", unit: "%", better: "up", desc: "헷갈리는 소리 없이 말한 단어 비율" },
  { k: "response_latency_median_s", src: "fluency", label: "대답 시작까지", unit: "초", better: "down", desc: "AI 말이 끝난 뒤 말을 시작하기까지" },
];
// Metrics for Korean practice sessions (labels in English).
const METRICS_KO = [
  { k: "error_free_ratio_pct", src: "accuracy", label: "Error-free turns", unit: "%", better: "up", desc: "Turns without grammar errors" },
  { k: "errors_per_100_words", src: "accuracy", label: "Errors per 100 words", unit: "", better: "down", desc: "Lower is better" },
  { k: "spm", src: "fluency", label: "Speaking speed", unit: "syl/min", better: "up", desc: "Syllables per minute (natives: ~250-350)" },
  { k: "mean_length_of_run", src: "fluency", label: "Words between pauses", unit: "words", better: "up", desc: "How long you talk without stopping" },
  { k: "fillers_per_100", src: "fluency", label: "Fillers", unit: "/100 words", better: "down", desc: "Sounds like 음, 어" },
  { k: "long_pauses", src: "fluency", label: "Pauses over 1 s", unit: "", better: "down", desc: "Times you got stuck" },
  { k: "response_latency_median_s", src: "fluency", label: "Time to answer", unit: "s", better: "down", desc: "From the end of the AI's turn to your first word" },
];

function findSpan(text, span, from = 0) {
  const lower = text.toLowerCase();
  const s = span.toLowerCase();
  const isWord = (c) => /[\w']/.test(c || "");
  let i = lower.indexOf(s, from);
  while (i !== -1) {
    const okL = !isWord(s[0]) || !isWord(lower[i - 1]);
    const okR = !isWord(s[s.length - 1]) || !isWord(lower[i + s.length]);
    if (okL && okR) return i;
    i = lower.indexOf(s, i + 1);
  }
  return lower.indexOf(s, from);
}

function markErrors(text, errors) {
  const ranges = [];
  for (const e of errors) {
    const i = findSpan(text, e.span);
    if (i === -1) continue;
    const r = { start: i, end: i + e.span.length, e };
    if (!ranges.some((x) => r.start < x.end && r.end > x.start)) ranges.push(r);
  }
  ranges.sort((a, b) => a.start - b.start);
  let out = "", pos = 0;
  for (const r of ranges) {
    out += esc(text.slice(pos, r.start)) + `<del>${esc(text.slice(r.start, r.end))}</del><ins>${esc(r.e.correction)}</ins>`;
    pos = r.end;
  }
  return out + esc(text.slice(pos));
}

function makePlayer(id) {
  const audio = new Audio(`/api/sessions/${encodeURIComponent(id)}/audio`);
  audio.preload = "auto";
  let stopAt = null, active = null;
  const reset = () => { if (active) active.classList.remove("on"); active = null; stopAt = null; };
  audio.addEventListener("timeupdate", () => { if (stopAt != null && audio.currentTime >= stopAt) { audio.pause(); reset(); } });
  audio.addEventListener("ended", reset);
  return {
    play(btn, start, end) {
      if (active === btn) { audio.pause(); reset(); return; }
      reset();
      active = btn;
      btn.classList.add("on");
      stopAt = end;
      audio.currentTime = Math.max(0, start);
      audio.play().catch(() => reset());
    },
    stop() { audio.pause(); reset(); },
  };
}

const playBtn = (start, end) => `<button class="play" data-start="${start}" data-end="${end}" title="${L("녹음 듣기", "Play recording")}">${ICON_PLAY}</button>`;

function metricCard(def, a) {
  const v = a[def.src]?.[def.k];
  const prev = a.previous?.[def.src]?.[def.k];
  let delta = "";
  if (v != null && prev != null) {
    const d = Math.round((v - prev) * 100) / 100;
    if (d === 0) delta = `<div class="delta same">${L("지난번과 같음", "Same as last time")}</div>`;
    else {
      const good = (d > 0) === (def.better === "up");
      delta = `<div class="delta ${good ? "up" : "down"}">${d > 0 ? "▲" : "▼"} ${Math.abs(d)} (${L("지난번", "last time")} ${prev})</div>`;
    }
  }
  return `<div class="card metric"><div class="label">${def.label}</div>
    <div class="value">${v == null ? "-" : v}${v != null && def.unit ? `<small>${def.unit}</small>` : ""}</div>
    ${delta || `<div class="desc">${def.desc}</div>`}</div>`;
}

async function viewReport(id) {
  const data = await api(`/api/sessions/${encodeURIComponent(id)}`);
  const meta = data.meta || {};
  const a = data.analysis;
  const turns = data.transcript?.turns || [];
  const player = makePlayer(id);
  const title = meta.topic_label || meta.topic || L("대화", "Conversation");
  const ko = meta.language === "ko";
  const head = `<div class="page-head"><div>
      <h1>${esc(title)}</h1>
      <p>${fmtDate(meta.started_at)} · ${meta.exam ? L("시험 모드", "Test mode") : esc(levelTxt(meta.level))} · ${fmtTime(meta.duration_s)}${a ? L(` · 내 발화 ${a.accuracy.utterances}개, ${a.fluency.words}단어`, ` · ${a.accuracy.utterances} turns, ${a.fluency.words} words`) : ""}</p>
    </div>
    <div class="row"><button class="btn" id="reanalyze">${L("다시 분석", "Analyze again")}</button><button class="btn danger" id="delete">${L("삭제", "Delete")}</button></div>
  </div>`;

  const utterText = Object.fromEntries((a?.utterances || []).map((u) => [u.id, u.text]));
  const transcriptHtml = turns.map((t) => t.role === "user"
    ? `<div class="t-row me"><span class="who">${L("나", "Me")}</span><span>${esc(utterText[t.id] || t.text)}</span>${playBtn(t.audio_start, t.audio_end + 0.3)}</div>`
    : `<div class="t-row"><span class="who">AI</span><span>${esc(t.text)}${t.interrupted ? `<span class="cut">${L("(끼어듦)", "(interrupted)")}</span>` : ""}</span><span></span></div>`).join("")
    || `<div class="empty">${L("대화 내용이 없어요.", "Nothing was said.")}</div>`;

  if (!a) {
    view.innerHTML = `<div class="page">${head}
      <div class="card"><h2>${L("아직 피드백이 없어요", "No feedback yet")}</h2><p class="muted">${L("‘다시 분석’을 누르면 이 대화의 피드백을 만들어요.", "Click “Analyze again” to create feedback for this conversation.")}</p></div>
      <div class="section"><h2>${L("전체 대화", "Full transcript")}</h2><div class="card transcript">${transcriptHtml}</div></div></div>`;
  } else {
    const f = a.fluency, s = a.summary || {};
    const withErr = a.grammar.filter((g) => g.errors.length);
    const natural = a.grammar.filter((g) => g.natural_alternative);
    const pauses = f.long_pause_list || [];
    const corrections = a.grammar.flatMap((g) => g.self_corrections || []);
    const practice = a.grammar.filter((g) => g.errors.length || g.natural_alternative).slice(0, 5);

    const failed = a.grammar.filter((g) => g.failed);
    const failedHtml = failed.length
      ? `<div class="banner bad">${L(`발화 ${failed.length}개는 분석하지 못했어요 (LLM 응답 오류). ‘다시 분석’으로 다시 시도할 수 있어요.`, `${failed.length} turns could not be analyzed (LLM error). Use “Analyze again” to retry.`)}</div>` : "";
    const grammarHtml = failedHtml + (withErr.length ? withErr.map((g) => `<div class="card err-card">
        <div class="head">${playBtn(g.start - 0.2, g.end + 0.3)}<span class="ts">${fmtTime(g.start)}</span>
          ${[...new Set(g.errors.map((e) => e.type))].map((t) => `<span class="chip accent">${errorType(t)}</span>`).join("")}</div>
        <div class="sentence">${markErrors(g.original, g.errors)}</div>
        <ul class="err-list">${g.errors.map((e) => `<li>
          <div><code>${esc(e.span)}</code> → <code>${esc(e.correction)}</code>
            <span class="chip ${e.severity === "major" ? "bad" : ""}">${e.severity === "major" ? L("중요", "major") : L("가벼움", "minor")}</span>
            ${e.uncertain ? `<span class="chip warn">${L("음성 인식 불확실 · 녹음으로 확인", "Unclear recording · listen to check")}</span>` : ""}</div>
          ${e.explanation_ko ? `<div class="muted">${esc(e.explanation_ko)}</div>` : ""}</li>`).join("")}</ul>
        <div class="fixed">${L("고친 문장", "Corrected")}: <b>${esc(g.corrected)}</b></div></div>`).join("")
      : failed.length ? "" : `<div class="card empty">${L("발견된 문법 오류가 없어요.", "No grammar errors found.")}</div>`);

    const pauseHtml = pauses.length ? pauses.map((p) => `<div class="card list-item">${playBtn(p.t - 2.5, p.t + p.duration + 2)}
        <div class="body"><div>…${esc(p.before)}<span class="pause-mark">⏸ ${p.duration}${L("초", " s")}</span>${esc(p.after)}…</div>
        <div class="small muted">${fmtTime(p.t)} · ${p.kind === "mid_clause" ? L("문장 중간에서 막힘", "stuck mid-sentence") : L("문장 사이 쉼", "pause between sentences")}</div></div></div>`).join("")
      : `<div class="card empty">${L("1초 넘게 막힌 곳이 없어요.", "No pauses over 1 second.")}</div>`;

    const naturalHtml = natural.length ? natural.map((g) => `<div class="card list-item">${playBtn(g.start - 0.2, g.end + 0.3)}
        <div class="body"><div class="muted">${esc(g.corrected)}</div><div class="natural">→ ${esc(g.natural_alternative)}</div></div></div>`).join("")
      : `<div class="card empty">${L("이미 자연스럽게 말했어요.", "You already sounded natural.")}</div>`;

    const fillers = Object.entries(f.filler_breakdown || {});
    const stumbleHtml = `<div class="card"><div class="grid" style="gap:16px">
        <div><h3>${L("필러", "Fillers")}</h3><p class="muted small">${L(`um, uh처럼 생각할 시간을 버는 말이에요. 100단어당 ${f.fillers_per_100 ?? 0}회.`, `Sounds like 음 and 어 that buy thinking time. ${f.fillers_per_100 ?? 0} per 100 words.`)}</p>
          <div class="row" style="flex-wrap:wrap">${fillers.map(([k, v]) => `<span class="chip">${esc(k)} ${L(`${v}회`, `×${v}`)}</span>`).join("") || `<span class="muted">${L("없음", "None")}</span>`}</div></div>
        <div><h3>${L("반복", "Repetitions")}</h3><div class="row" style="flex-wrap:wrap">${(f.repetition_list || []).map((r) => `<span class="chip">"${esc(r.text)}"</span>`).join("") || `<span class="muted">${L("없음", "None")}</span>`}</div></div>
        <div><h3>${L("말하다 고친 부분", "Self-corrections")}</h3><p class="muted small">${L("스스로 알아채고 고친 건 좋은 신호예요.", "Noticing and fixing your own mistakes is a good sign.")}</p>
          <div class="row" style="flex-wrap:wrap">${corrections.map((c) => `<span class="chip ok">"${esc(c)}"</span>`).join("") || `<span class="muted">${L("없음", "None")}</span>`}</div></div>
      </div></div>`;

    const pr = a.pronunciation;
    const pronIssues = pr?.issues || [];
    const pronHtml = ko
      ? '<div class="card empty">Pronunciation checks are available for English practice only for now.</div>'
      : !pr
      ? '<div class="card empty">이 대화는 발음 확인 기능이 생기기 전에 분석됐어요. ‘다시 분석’을 누르면 확인해요.</div>'
      : pr.error ? `<div class="banner bad">발음을 확인하지 못했어요: ${esc(pr.error)}</div>`
      : `<p class="muted small" style="margin:0">한국어 화자가 자주 헷갈리는 소리(r/l, f/p, v/b, th, z, 긴/짧은 모음 등)를 단어별로 확인했어요.
          ${pr.scored_words}단어 중 ${pr.scored_words - pr.words_with_issues}단어는 헷갈리는 소리 없이 말했어요.</p>
        ${s.pronunciation_comment_ko ? `<div class="card summary">${esc(s.pronunciation_comment_ko)}</div>` : ""}
        ${pr.by_type.length ? pr.by_type.map((g) => `<div class="card err-card">
          <div class="head"><span class="chip accent">${esc(g.label)}</span><span class="muted small">${g.count}회</span></div>
          ${g.tip ? `<div>${esc(g.tip)}</div>` : ""}
          <ul class="err-list">${pronIssues.filter((i) => i.expected === g.expected && i.heard === g.heard).map((i) => `<li>
            <div class="row">${playBtn(i.t - 0.25, i.end + 0.25)}<b>${esc(i.word)}</b>${i.heard_as ? `<span class="muted">‘${esc(i.heard_as)}’(으)로 들림</span>` : ""}
            <span class="muted small">${fmtTime(i.t)} · /${esc(i.phones.join(" "))}/</span></div></li>`).join("")}</ul>
          </div>`).join("") : '<div class="card empty">다른 소리로 들린 곳이 없어요.</div>'}
        <p class="muted small">녹음만으로 판단하는 자동 확인이라 틀릴 수 있어요. ▶로 직접 들어 보세요.</p>`;

    const ex = a.exam;
    const uById = Object.fromEntries((a.utterances || []).map((u) => [u.id, u]));
    const examScoreHtml = !ex ? "" : ex.error
      ? `<div class="banner bad">예상 점수를 계산하지 못했어요: ${esc(ex.error)}</div>`
      : `<div class="card"><div class="exam-score"><div class="big">${esc(String(ex.overall))}${ex.level ? `<small class="muted"> · Level ${ex.level}</small>` : ""}</div>
          <div><b>${esc(ex.label)} 예상 점수</b><div class="muted small">${esc(ex.scale)} · 녹음으로 추정한 참고용 점수예요</div></div></div>
          <div class="crit">${ex.criteria.map((c) => `<div><b>${esc(c.name)} · ${esc(String(c.score))}</b><span class="muted small">${esc(c.comment_ko)}</span></div>`).join("")}</div>
          ${(ex.advice_ko || []).length ? `<ul style="margin:14px 0 0;padding-left:18px">${ex.advice_ko.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>`;
    const examQHtml = !ex ? "" : ex.questions.map((q) => {
      const us = (q.utterances || []).map((id) => uById[id]).filter(Boolean);
      const play = us.length ? playBtn(us[0].start - 0.2, us[us.length - 1].end + 0.3) : "";
      return `<div class="card err-card"><div class="head">${play}<span class="chip accent">${esc(q.part)}</span>
          <span class="muted small">${q.spoken_s}초 / ${q.limit_s}초${q.accuracy_pct != null ? ` · 정확도 ${q.accuracy_pct}%` : ""}</span></div>
        <div style="white-space:pre-wrap"><b>${esc(q.question)}</b></div>
        <div class="sentence">${q.answer ? esc(q.answer) : '<span class="muted">(답변 없음)</span>'}</div>
        ${q.comment_ko ? `<div class="muted">${esc(q.comment_ko)}</div>` : ""}
        ${q.better_answer ? `<div class="natural">→ ${esc(q.better_answer)}</div>` : ""}</div>`;
    }).join("");

    const tabs = [
      ...(ex ? [["exam", `${L("문항별", "Questions")} ${ex.questions.length}`, examQHtml]] : []),
      ["grammar", `${L("문법 오류", "Grammar")} ${withErr.reduce((n, g) => n + g.errors.length, 0)}`, grammarHtml],
      ["pauses", `${L("막힌 지점", "Pauses")} ${pauses.length}`, pauseHtml],
      ["natural", `${L("더 자연스러운 표현", "More natural")} ${natural.length}`, naturalHtml],
      ...(ko ? [] : [["pron", `발음 ${pronIssues.length}`, pronHtml]]),
      ["stumble", L("버벅인 부분", "Hesitations"), stumbleHtml],
      ["transcript", L("전체 대화", "Transcript"), `<div class="card transcript">${transcriptHtml}</div>`],
    ];

    view.innerHTML = `<div class="page">${head}
      ${examScoreHtml}
      ${s.overall_ko ? `<div class="card summary">${esc(s.overall_ko)}</div>` : ""}
      <div class="section grid metrics">${(ko ? METRICS_KO : METRICS).map((d) => metricCard(d, a)).join("")}</div>
      ${s.fluency_comment_ko ? `<p class="muted" style="margin:14px 2px 0">${esc(s.fluency_comment_ko)}</p>` : ""}
      ${(s.priorities_ko || []).length ? `<div class="section"><h2>${L("가장 먼저 고칠 것", "Fix these first")}</h2><div class="card"><ol class="priorities">${s.priorities_ko.slice(0, 3).map((p) => `<li><span>${esc(p)}</span></li>`).join("")}</ol></div></div>` : ""}
      <div class="section">
        <div class="tabs">${tabs.map(([k, label], i) => `<button data-tab="${k}" class="${i === 0 ? "on" : ""}">${label}</button>`).join("")}</div>
        <div id="tab-body" class="grid">${tabs[0][2]}</div>
      </div>
      <div class="section cols">
        <div><h2 style="margin-bottom:12px">${L("잘한 점", "What went well")}</h2><div class="card"><ul style="margin:0;padding-left:18px">${(s.strengths_ko || []).map((x) => `<li>${esc(x)}</li>`).join("") || "<li class='muted'>-</li>"}</ul></div></div>
        <div><h2 style="margin-bottom:12px">${L("다시 말해보기", "Say it again")}</h2><div class="card"><p class="muted small" style="margin-top:0">${L("소리 내어 따라 말해 보세요.", "Read these out loud.")}</p><ul style="margin:0;padding-left:18px">${practice.map((g) => `<li>${esc(g.natural_alternative || g.corrected)}</li>`).join("") || "<li class='muted'>-</li>"}</ul></div></div>
      </div>
    </div>`;

    $$(".tabs button").forEach((b) => b.addEventListener("click", () => {
      player.stop();
      $$(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
      $("#tab-body").innerHTML = tabs.find(([k]) => k === b.dataset.tab)[2];
    }));
  }

  view.addEventListener("click", onPlay);
  function onPlay(e) {
    const btn = e.target.closest(".play");
    if (btn) player.play(btn, +btn.dataset.start, +btn.dataset.end);
  }

  const off = onMessage((m) => {
    if (m.type === "analysis_done" && m.session === id) route();
    if (m.type === "analysis" && m.session === id) toast(m.message);
    if (m.type === "analysis_failed" && m.session === id) toast(L("분석 실패: ", "Analysis failed: ") + m.message);
  });
  unmount = () => { off(); player.stop(); view.removeEventListener("click", onPlay); };

  $("#reanalyze").addEventListener("click", async () => {
    try { await api(`/api/sessions/${encodeURIComponent(id)}/analyze`, { method: "POST" }); toast(L("피드백을 다시 만드는 중이에요", "Creating the feedback again")); }
    catch (e) { toast(e.message); }
  });
  $("#delete").addEventListener("click", async () => {
    if (!confirm(L("이 대화와 녹음을 삭제할까요? 되돌릴 수 없어요.", "Delete this conversation and its recording? This cannot be undone."))) return;
    try { await api(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }); toast(L("삭제했어요", "Deleted")); location.hash = "#/history"; }
    catch (e) { toast(e.message); }
  });
}

/* ================================================================ history */

function lineChart(points, fmt = (v) => v) {
  const W = 300, H = 100, P = 8;
  const vals = points.map((p) => p.v);
  let min = Math.min(...vals), max = Math.max(...vals);
  if (min === max) { min -= 1; max += 1; }
  const x = (i) => P + (i * (W - 2 * P)) / Math.max(1, points.length - 1);
  const y = (v) => H - P - ((v - min) / (max - min)) * (H - 2 * P);
  const line = points.map((p, i) => `${x(i).toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
  const area = `M${x(0)},${H - P} L${line.split(" ").join(" L")} L${x(points.length - 1)},${H - P} Z`;
  return `<svg viewBox="0 0 ${W} ${H + 16}" preserveAspectRatio="none">
    <path class="area" d="${area}"/><polyline class="line" points="${line}"/>
    ${points.map((p, i) => `<circle class="pt" cx="${x(i)}" cy="${y(p.v)}" r="3.5"><title>${esc(p.label)}: ${fmt(p.v)}</title></circle>`).join("")}
    <text class="axis" x="${P}" y="${H + 14}">${esc(points[0].label)}</text>
    <text class="axis" x="${W - P}" y="${H + 14}" text-anchor="end">${esc(points[points.length - 1].label)}</text>
  </svg>`;
}

async function viewHistory() {
  const sessions = await api("/api/sessions");
  const analyzed = sessions.filter((s) => s.analyzed).reverse();
  const korean = store.status.language === "ko";
  const charts = korean ? [
    ["error_free_ratio_pct", "Error-free turns", "%", "Higher is better"],
    ["spm", "Speaking speed", " syl/min", "Natives: about 250-350"],
    ["mean_length_of_run", "Words between pauses", " words", "Higher is better"],
    ["fillers_per_100", "Fillers (per 100 words)", "", "Lower is better"],
  ] : [
    ["error_free_ratio_pct", "오류 없는 문장", "%", "높을수록 좋아요"],
    ["wpm", "말 속도", " WPM", "높을수록 막힘 없이 말해요"],
    ["mean_length_of_run", "한 번에 이어 말한 단어", "단어", "높을수록 좋아요"],
    ["fillers_per_100", "필러 (100단어당)", "회", "낮을수록 좋아요"],
    ["clear_ratio_pct", "발음이 또렷한 단어", "%", "높을수록 좋아요"],
  ];
  const chartHtml = analyzed.length >= 2
    ? `<div class="grid charts">${charts.map(([k, label, unit, hint]) => {
        const pts = analyzed.filter((s) => s.metrics?.[k] != null).map((s) => ({ v: s.metrics[k], label: fmtDate(s.started_at) }));
        if (pts.length < 2) return "";
        return `<div class="card chart"><div class="top"><h3>${label}</h3><span class="now">${pts[pts.length - 1].v}<small class="muted">${unit}</small></span></div>
          <div class="muted small">${hint}</div>${lineChart(pts, (v) => v + unit)}</div>`;
      }).join("")}</div>`
    : `<div class="card empty">${L("피드백을 받은 대화가 2번 이상 쌓이면 변화 그래프가 보여요.", "Progress charts appear after two analyzed conversations.")}</div>`;
  view.innerHTML = `<div class="page">
    <div class="page-head"><div><h1>${L("기록", "History")}</h1><p>${L("대화할수록 어떻게 달라지는지 볼 수 있어요.", "See how you change over time.")}</p></div></div>
    ${chartHtml}
    <div class="section"><h2 style="margin-bottom:12px">${L("모든 대화", "All conversations")} (${sessions.length})</h2>
      <div class="grid sessions">${sessions.map(sessionRow).join("") || `<div class="card empty">${L("아직 대화 기록이 없어요.", "No conversations yet.")}</div>`}</div></div>
  </div>`;
}

/* ================================================================ settings */

async function viewSettings() {
  const opts = await getOptions(true);
  const s = opts.settings;
  const dev = opts.devices;
  const devSelect = (id, list, cur, def) => `<select id="${id}">
      <option value="">${L("시스템 기본 장치", "System default")}</option>
      ${list.map((d) => `<option value="${d.id}" ${String(cur) === String(d.id) ? "selected" : ""}>${esc(d.name)}</option>`).join("")}
    </select>`;
  const pick = (id, list, cur) => `<select id="${id}">${list.map((o) => `<option value="${esc(o.id)}" ${o.id === cur ? "selected" : ""}>${esc(o.label)}</option>`).join("")}</select>`;
  view.innerHTML = `<div class="page">
    <div class="page-head"><div><h1>${L("설정", "Settings")}</h1><p>${L("대화 중에는 바꿀 수 없어요.", "Settings cannot be changed during a conversation.")}</p></div></div>
    <div class="card">
      <div class="field"><label>${L("마이크", "Microphone")}<span class="hint">${L("헤드셋 마이크를 고르세요", "Choose your headset microphone")}</span></label>
        <div class="row">${devSelect("input_device", dev.inputs, s.input_device, dev.default_input)}<button class="btn" id="mic-test">${L("테스트", "Test")}</button></div></div>
      <div class="mic-test" id="mic-panel" hidden>
        <div class="meter"><div id="mic-meter"></div></div>
        <div id="mic-result" class="small"></div>
      </div>
      <div class="field"><label>${L("스피커", "Speaker")}<span class="hint">${L("헤드셋을 쓰면 AI 목소리가 마이크로 다시 들어가지 않아요", "With a headset, the AI's voice does not leak into the microphone")}</span></label>${devSelect("output_device", dev.outputs, s.output_device, dev.default_output)}</div>
      ${LANG === "en"
        ? `<div class="field"><label>AI voice</label>
        <div class="row"><select id="ko_voice">${opts.voices_ko.map((v) => `<option value="${v.id}" ${v.id === s.ko_voice ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</select>
        <button class="btn preview" data-for="ko_voice">Preview</button></div></div>`
        : `<div class="field"><label>AI 목소리</label>
        <div class="row"><select id="voice">${opts.voices.map((v) => `<option value="${v.id}" ${v.id === s.voice ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</select>
        <button class="btn preview" data-for="voice">미리 듣기</button></div></div>`}
      <div class="field"><label>${L("AI 말 속도", "AI speaking speed")}<span class="hint">${L("난이도별 속도에 곱해져요", "Multiplied by the speed for your level")}</span></label>
        <div class="row"><input type="range" id="tts_speed" min="0.8" max="1.2" step="0.05" value="${s.tts_speed}"><span id="tts_speed_v" class="chip">${s.tts_speed}×</span></div></div>
      <div class="field"><label>${L("기다려 주는 시간", "Patience")}<span class="hint">${L("길게 할수록 말하다 멈춰도 AI가 더 오래 기다려요", "Higher means the AI waits longer when you pause mid-sentence")}</span></label>
        <div class="row"><input type="range" id="patience_scale" min="0.7" max="2" step="0.1" value="${s.patience_scale}"><span id="patience_scale_v" class="chip">${s.patience_scale}×</span></div></div>
      <div class="field"><label>${L("말이 막혔을 때 도움", "Help when stuck")}<span class="hint">${L("한동안 말이 없으면 AI가 더 쉬운 질문으로 바꿔 줘요", "If you stay quiet for a while, the AI asks an easier question")}</span></label>
        <select id="help_after_s">${[[0, L("끄기", "Off")], [6, L("6초 후", "After 6 s")], [8, L("8초 후", "After 8 s")], [12, L("12초 후", "After 12 s")]].map(([v, l]) => `<option value="${v}" ${Number(s.help_after_s) === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
    </div>
    <div class="section"><h2 style="margin-bottom:12px">${L("AI 모델", "AI models")}</h2>
    <div class="card">
      <div class="field"><label>${L("대화 모델", "Conversation model")}<span class="hint">${L("대화 중에 답하는 AI. 바꾸면 모델을 새로 불러와요", "The AI that talks with you. Changing it reloads the model")}</span></label>${pick("chat_model", opts.llms, s.chat_model)}</div>
      <div class="field"><label>${L("피드백 분석 모델", "Feedback model")}<span class="hint">${L("대화가 끝난 뒤 문법·표현을 분석하고 점수를 매기는 AI. 대화 모델과 다르면 분석할 때 모델을 바꿔 불러와요 (시간이 더 걸려요)", "The AI that analyzes grammar and expressions after the conversation. If it differs from the conversation model, models are swapped for the analysis (takes longer)")}</span></label>${pick("analysis_model", opts.llms, s.analysis_model)}</div>
      <div class="field"><label>${L("음성 인식 (대화 중)", "Speech recognition (live)")}<span class="hint">${L("내 말을 실시간으로 알아듣는 모델", "Understands you during the conversation")}</span></label>${pick("asr_model", opts.asr_models, s.asr_model)}</div>
      <div class="field"><label>${L("음성 인식 (분석)", "Speech recognition (analysis)")}<span class="hint">${L("대화 후 녹음을 다시 정밀하게 듣는 모델", "Listens to the recording again after the conversation")}</span></label>${pick("analysis_asr_model", opts.asr_models, s.analysis_asr_model)}</div>
      <p class="muted small" style="margin:0">${L("목록에는 기본 모델, <code>freetalk.toml</code>의 <code>[llm_profiles]</code>, 설치된 Ollama 모델이 나와요.", "The list shows the default model, <code>[llm_profiles]</code> in <code>freetalk.toml</code>, and installed Ollama models.")}</p>
    </div></div>
    <div class="section row" style="justify-content:flex-end"><button class="btn primary" id="save">${L("저장", "Save")}</button></div>
    <p class="muted small">${opts.test_mode ? L("테스트 입력 모드", "Test input mode") : ""}</p>
  </div>`;

  const offMic = onMessage((m) => {
    if (m.type === "mic_level") $("#mic-meter").style.width = `${Math.round(m.v * 100)}%`;
  });
  unmount = offMic;
  $("#mic-test").addEventListener("click", async (e) => {
    const btn = e.target;
    const value = $("#input_device").value;
    btn.disabled = true;
    $("#mic-panel").hidden = false;
    $("#mic-result").innerHTML = `<span class="muted">${L("4초 동안 영어로 아무 말이나 해 보세요…", "Say anything in Korean for 4 seconds…")}</span>`;
    try {
      const r = await api("/api/mic/test", { method: "POST", body: { device: value === "" ? null : Number(value) } });
      $("#mic-result").innerHTML = `<div class="row" style="flex-wrap:wrap">
          <span class="chip ${r.ok ? "ok" : "warn"}">${esc(r.verdict)}</span>
          <span class="muted">${L(`최대 음량 ${r.peak_db} dB · 말소리 ${r.speech_s}초`, `Peak ${r.peak_db} dB · speech ${r.speech_s} s`)}</span>
          <button class="btn" id="mic-play">${L("녹음 듣기", "Play recording")}</button></div>
        ${r.text ? `<div style="margin-top:8px">${L("알아들은 말", "Heard")}: <b>${esc(r.text)}</b></div>` : ""}`;
      $("#mic-play").addEventListener("click", () => new Audio(`/api/mic/test.wav?t=${Date.now()}`).play().catch((err) => toast(err.message)));
    } catch (err) {
      $("#mic-result").innerHTML = `<span class="chip bad">${esc(err.message)}</span>`;
    }
    $("#mic-meter").style.width = "0%";
    btn.disabled = false;
  });

  for (const k of ["tts_speed", "patience_scale"]) {
    $(`#${k}`).addEventListener("input", (e) => { $(`#${k}_v`).textContent = `${e.target.value}×`; });
  }
  $$(".preview").forEach((btn) => btn.addEventListener("click", async (e) => {
    e.target.disabled = true;
    try {
      const res = await api("/api/tts/preview", { method: "POST", body: { voice: $(`#${btn.dataset.for}`).value, speed: +$("#tts_speed").value } });
      const url = URL.createObjectURL(await res.blob());
      const audio = new Audio(url);
      audio.addEventListener("ended", () => URL.revokeObjectURL(url));
      await audio.play();
    } catch (err) { toast(err.message); }
    e.target.disabled = false;
  }));
  $("#save").addEventListener("click", async () => {
    const dev = (id) => ($(`#${id}`).value === "" ? null : Number($(`#${id}`).value));
    try {
      await api("/api/settings", { method: "PUT", body: {
        input_device: dev("input_device"), output_device: dev("output_device"), ...(LANG === "en" ? { ko_voice: $("#ko_voice").value } : { voice: $("#voice").value }),
        tts_speed: +$("#tts_speed").value, patience_scale: +$("#patience_scale").value, help_after_s: +$("#help_after_s").value,
        chat_model: $("#chat_model").value, analysis_model: $("#analysis_model").value,
        asr_model: $("#asr_model").value, analysis_asr_model: $("#analysis_asr_model").value,
      } });
      await getOptions(true);
      toast(L("저장했어요", "Saved"));
    } catch (e) { toast(e.message); }
  });
}

/* ================================================================ start */

window.addEventListener("hashchange", route);
connect();
api("/api/status").then(setStatus).catch(() => {}).finally(route);
