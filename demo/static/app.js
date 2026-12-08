/* 뉴스 진위 판별 시연 화면 (빌드 도구 없이 그대로 동작) */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, REDUCED ? 0 : ms));

// 화면 문구는 여기 한곳에 모아 둔다 (설명 문장 없이 이름표만)
const KIND = { TT: "실제 뉴스", TT_x: "맥락 불일치", TF: "거짓 텍스트", FT: "AI 이미지", FF: "둘 다 가짜" };
const STAGES = ["photo", "text", "context"];
const KEY_OF = { 1: "photo", 2: "text", 3: "context" };
const STAGE_WORD = {
  photo: { pass: "실제 이미지", flag: "AI 생성 이미지" },
  text: { pass: "사실", flag: "거짓" },
  context: { pass: "일치", flag: "불일치" },
};
// 최종 판정에서 어느 단계에 걸렸는지 (단계 이름 없이도 뜻이 통하게)
const CAUGHT = { photo: "AI 생성 이미지", text: "거짓 텍스트", context: "이미지–텍스트 불일치" };
const METER = {
  photo: { ends: ["실제", "AI"], label: "AI 점수", zone: "right" },
  text: { ends: ["사실", "거짓"], label: "거짓 확률", zone: "right" },
  context: { ends: ["불일치", "일치"], label: "코사인 유사도", zone: "left" },
};
const JOIN = {
  idle: "1·2단계 통과 시 3단계 진행",
  go: "통과 → 3단계 진행",
  stop: "탐지 → 3단계 생략",
  hold: "확인 불가 → 3단계 생략",
};
const RUN_TAG = { evaluation: "평가 기록", live: "실시간 기록", now: "실시간" };
const METRICS = [
  ["accuracy", "Accuracy", "↑"],
  ["false_precision", "Precision", "↑"],
  ["false_recall", "Recall", "↑"],
  ["false_f1", "F1", "↑"],
  ["balanced_accuracy", "Bal. Acc.", "↑"],
  ["fpr", "FPR", "↓"],
];
const TYPES = ["TT", "TT_x", "TF", "FT", "FF"];
const HANGUL = /[ㄱ-ㆎ가-힣]/;

const state = { config: null, examples: [], current: null, run: 0, upload: null, cropBox: null, reason: null };

/* ---------------- 시작 ---------------- */
async function init() {
  bindTabs();
  bindUpload();
  bindReason();
  $("#rerun").addEventListener("click", () => state.current && rerun(state.current));
  window.addEventListener("resize", fitPhoto);
  if ("ResizeObserver" in window) new ResizeObserver(fitPhoto).observe($("#photo"));
  resetFlow();
  try {
    state.config = await (await fetch("/api/config")).json();
    const ex = await (await fetch("/api/examples")).json();
    state.examples = ex.examples || [];
    renderHeader();
    renderStrip(ex.hint);
    renderCompare();
    pollModels();
  } catch (err) {
    setStatus("error", "서버 연결 안 됨");
  }
}

function renderHeader() {
  const p = state.config.profile;
  for (const key of STAGES) $(`#stage-${key} [data-field="model"]`).textContent = p[key].model;
}

// 상단 오른쪽 상태 표시: 정상(ready)이면 숨기고, 준비 중·문제가 있을 때만 보인다 (발표자용)
function setStatus(kind, text, title = "") {
  const el = $("#model-status");
  el.dataset.state = kind;
  el.textContent = text;
  if (title) el.title = title; else el.removeAttribute("title");
  $("#model-chip").hidden = kind === "ready";
}

async function pollModels() {
  const live = state.config.live;
  if (live.models_error) {
    setStatus("error", "모델 오류", live.models_error);
    return;
  }
  if (live.models_ready) {
    if (live.api_key) setStatus("ready", "실시간 분석 가능");
    else setStatus("nokey", "API 키 없음", "2단계 텍스트 사실 검증에 Claude API 키가 필요해요");
    return;
  }
  setStatus("loading", "모델 준비 중");
  await new Promise((r) => setTimeout(r, 3000));
  try {
    state.config.live = (await (await fetch("/api/config")).json()).live;
  } catch (err) { /* 다음에 다시 */ }
  pollModels();
}

function bindTabs() {
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-pressed", String(t === tab)));
    $("#view-judge").hidden = tab.dataset.view !== "judge";
    $("#view-compare").hidden = tab.dataset.view !== "compare";
    hideTip();
    if (tab.dataset.view === "judge") fitPhoto();
  }));
}

/* ---------------- 예시 줄 ---------------- */
function renderStrip(hint) {
  const strip = $("#strip");
  strip.innerHTML = "";
  for (const ex of state.examples) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "tile";
    b.setAttribute("role", "listitem");
    b.dataset.id = ex.id;
    b.innerHTML = `<span class="tile-thumb"><img alt="" loading="lazy"></span><span class="tile-kind"></span>`;
    $("img", b).src = ex.image_url;
    const kind = KIND[ex.kind] || ex.kind;
    $(".tile-kind", b).textContent = kind;
    b.title = ex.source ? `${kind} (${ex.source})` : kind;
    b.setAttribute("aria-label", b.title);
    b.addEventListener("click", () => selectExample(ex));
    strip.appendChild(b);
  }
  const add = document.createElement("button");
  add.type = "button";
  add.className = "tile tile-add";
  add.dataset.id = "__upload";
  add.setAttribute("role", "listitem");
  add.innerHTML = `<span class="tile-thumb" aria-hidden="true">+</span><span class="tile-kind">직접 넣기</span>`;
  add.addEventListener("click", openUpload);
  strip.appendChild(add);
  if (!state.examples.length && hint) {
    $("#news-empty").textContent = "예시 묶음이 없어요";
    $("#news-empty").title = hint;
  }
}

function markTile(id) {
  document.querySelectorAll(".tile").forEach((t) => t.setAttribute("aria-current", String(t.dataset.id === id)));
}

/* ---------------- 뉴스 한 건 ---------------- */
function showNews({ imageUrl, caption, captionKo, outlet, tag, live, canRerun }) {
  $("#news-empty").hidden = true;
  $("#upload").hidden = true;
  $("#news-body").hidden = false;
  const img = $("#photo-img");
  $("#crop-mark").hidden = true;
  img.style.width = img.style.height = "0px";
  img.onload = fitPhoto;
  img.src = imageUrl;
  img.alt = caption;
  const cap = $("#caption");
  const korean = HANGUL.test(caption);
  cap.className = korean ? "caption ko clamp3" : "caption clamp3";
  cap.lang = korean ? "ko" : "en";
  cap.title = caption;
  $("#caption-text").textContent = caption;
  const ko = $("#caption-ko");
  ko.textContent = captionKo || "";
  ko.title = captionKo || "";
  ko.className = "caption-ko clamp2";
  ko.hidden = !captionKo;
  $("#outlet").textContent = outlet || "";
  const runTag = $("#run-tag");
  runTag.textContent = tag || "";
  runTag.dataset.live = live ? "1" : "0";
  const rerunBtn = $("#rerun");
  rerunBtn.hidden = !canRerun;
  rerunBtn.textContent = canRerun === "edit" ? "다시 넣기" : "실시간 분석";
}

function fitPhoto() {
  // 사진 칸(남는 높이)에 맞춰 사진 크기를 정한다. 작은 사진은 2배까지 키운다.
  const img = $("#photo-img"), box = $("#photo");
  if (!img.naturalWidth || !box.clientWidth || !box.clientHeight) return;
  const s = Math.min(box.clientWidth / img.naturalWidth, box.clientHeight / img.naturalHeight, 2);
  img.style.width = `${Math.floor(img.naturalWidth * s)}px`;
  img.style.height = `${Math.floor(img.naturalHeight * s)}px`;
  placeCropMark();
}

function placeCropMark() {
  const img = $("#photo-img");
  const mark = $("#crop-mark");
  if (!img.naturalWidth || mark.dataset.show !== "1") { mark.hidden = true; return; }
  const nw = img.naturalWidth, nh = img.naturalHeight;
  const scale = img.clientWidth / nw;
  // 1단계가 알려 준 자리(원본 사진 좌표). 없으면 가운데 256×256.
  const b = state.cropBox;
  const side = b ? b.size : Math.min(256, nw, nh);
  const left = b ? b.left : (nw - side) / 2;
  const top = b ? b.top : (nh - side) / 2;
  mark.style.left = `${left * scale}px`;
  mark.style.top = `${top * scale}px`;
  mark.style.width = mark.style.height = `${side * scale}px`;
  mark.classList.toggle("small", side * scale < 90);   // 칸이 작으면 이름표는 숨긴다
  mark.classList.toggle("label-in", top * scale < 24); // 사진 위 끝에 붙으면 이름표를 칸 안에
  mark.hidden = false;
}

async function flashCropMark() {
  const mark = $("#crop-mark");
  mark.dataset.show = "1";
  placeCropMark();
  mark.classList.add("focus");
  await sleep(1100);
  mark.classList.remove("focus");
}

/* ---------------- 판정 흐름 ---------------- */
function resetFlow() {
  for (const key of STAGES) {
    const el = $(`#stage-${key}`);
    el.dataset.status = "idle";
    const verdict = $('[data-field="verdict"]', el);
    verdict.textContent = "대기 중";
    verdict.removeAttribute("title");
    renderMeterIdle($('[data-field="meter"]', el), key);
    $('[data-field="extra"]', el).innerHTML = "";
  }
  setJoin("idle");
  const v = $("#verdict");
  v.dataset.verdict = "none";
  $("#verdict-word").textContent = "";
  setWhy([]);
  $("#versus").hidden = true;
  $("#crop-mark").dataset.show = "0";
  $("#crop-mark").hidden = true;
  $("#caption").classList.remove("checking", "flagged");
  state.cropBox = null;
  state.reason = null;
  closeReason();
}

function setPending(key) {
  const el = $(`#stage-${key}`);
  el.dataset.status = "pending";
  $('[data-field="verdict"]', el).innerHTML = '<span class="spinner" aria-hidden="true"></span>확인 중';
  if (key === "text") $("#caption").classList.add("checking");
}

function setJoin(kind) {
  $("#join").dataset.state = kind;
  $("#join-text").textContent = JOIN[kind];
}

const clamp01 = (x) => Math.max(0, Math.min(1, x));

function sci(v) {
  // 아주 작은 AI 점수는 9.14×10⁻⁵ 꼴로 (0.0000914보다 읽기 쉽게)
  if (!(v > 0)) return "0";
  if (v >= 0.01) return v.toFixed(3);
  let e = Math.floor(Math.log10(v));
  let m = (v / 10 ** e).toFixed(2);
  if (m === "10.00") { m = "1.00"; e += 1; }
  return `${m}×10<sup>${e < 0 ? "−" : ""}${Math.abs(e)}</sup>`;
}

function meterSpec(key, score, thr) {
  if (key === "photo") {
    const pos = (v) => clamp01((Math.log10(Math.max(v, 1e-6)) + 6) / 6);
    return { pos: pos(score), thr: pos(thr), value: sci(score), rule: sci(thr) };
  }
  if (key === "text") {
    return { pos: clamp01(score), thr: clamp01(thr), value: `${Math.round(score * 100)}%`, rule: `${Math.round(thr * 100)}%` };
  }
  const lo = -0.05, hi = 0.45;
  const pos = (v) => clamp01((v - lo) / (hi - lo));
  return { pos: pos(score), thr: pos(thr), value: score.toFixed(3), rule: thr.toFixed(3) };
}

function meterFrame(key, track) {
  const m = METER[key];
  return `<div class="meter"><span>${m.ends[0]}</span><div class="meter-track">${track}</div><span>${m.ends[1]}</span></div>`;
}

function renderMeterIdle(el, key) {
  el.classList.add("idle");
  el.innerHTML = meterFrame(key, "") + '<div class="meter-nums"></div>';
}

function renderMeter(el, key, score, thr) {
  const m = meterSpec(key, score, thr);
  const zone = METER[key].zone === "right"
    ? `<span class="meter-zone right" style="left:${m.thr * 100}%"></span>`
    : `<span class="meter-zone left" style="width:${m.thr * 100}%"></span>`;
  el.classList.remove("idle");
  el.innerHTML = meterFrame(key, `${zone}<span class="meter-tick" style="left:${m.thr * 100}%"></span>
      <span class="meter-dot"></span>`) +
    `<div class="meter-nums"><span>${METER[key].label} <b>${m.value}</b></span><span>임계값 ${m.rule}</span></div>`;
  const dot = $(".meter-dot", el);
  requestAnimationFrame(() => requestAnimationFrame(() => { dot.style.left = `${m.pos * 100}%`; }));
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function domainOf(url) {
  try { return new URL(url).hostname.replace(/^www\./, ""); } catch (e) { return ""; }
}

function renderStage(key, e) {
  const el = $(`#stage-${key}`);
  el.dataset.status = e.status;
  const verdict = $('[data-field="verdict"]', el);
  const meter = $('[data-field="meter"]', el);
  const extra = $('[data-field="extra"]', el);
  if (e.model) $('[data-field="model"]', el).textContent = e.model;
  extra.innerHTML = "";
  const shown = e.status === "pass" || e.status === "flag";

  if (shown) {
    verdict.innerHTML = `<span class="icon" aria-hidden="true">${e.status === "pass" ? "✓" : "!"}</span>` +
      STAGE_WORD[key][e.status];
    renderMeter(meter, key, e.score, e.threshold);
  } else {
    renderMeterIdle(meter, key);
    if (e.status === "skip") {
      verdict.textContent = "생략";
    } else if (e.status === "error") {
      verdict.innerHTML = '<span class="icon" aria-hidden="true">?</span>확인 불가';
      extra.innerHTML = `<p class="error-text clamp2">${esc(e.error || "알 수 없는 오류")}</p>`;
      $(".error-text", extra).title = e.error_detail || e.error || "";
    }
  }

  const d = e.detail || {};
  // 1단계 입력 패치는 사진 위 노란 상자(입력 패치)로만 보여 준다 (짧은 시연에서 같은 정보를 두 번 보이지 않게)
  if (key === "photo" && shown && d.crop) state.cropBox = d.box || null;
  if (key === "text") {
    closeReason();
    const first = (d.sources || [])[0];
    state.reason = shown && d.reason ? {
      ko: d.reason_ko || "", en: d.reason,
      source: first ? { url: first.url, title: (first.title || "").trim(), dom: domainOf(first.url) } : null,
    } : null;
  }
  if (key === "text" && shown) {
    // 평소엔 2줄, 누르면 전체 문장이 그 자리 위에 펼쳐진다 (openReason)
    const reason = d.reason
      ? `<p class="reason clamp2" role="button" tabindex="0" aria-expanded="false" aria-controls="reason-pop"` +
        `${d.reason_ko ? "" : ' lang="en"'}>${esc(d.reason_ko || d.reason)}</p>`
      : "";
    const sources = (d.sources || []).slice(0, 1).map((s) => {
      const dom = domainOf(s.url), title = (s.title || "").trim();
      const text = title && title !== dom
        ? `<span class="t">${esc(title)}</span><span class="d">${esc(dom)}</span>`
        : `<span class="t">${esc(dom || s.url)}</span>`;
      return `<li><a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer" title="${esc(title || s.url)}">${text}</a></li>`;
    }).join("");
    extra.innerHTML = reason + (sources ? `<ul class="sources" aria-label="찾은 근거">${sources}</ul>` : "");
  }
  // 한국어 글은 영어로 옮겨 비교한다: 옮긴 글은 판정에 마우스를 올리면 보인다
  if (key === "context" && shown && d.caption_en) verdict.title = `영어 번역 후 비교: ${d.caption_en}`;
  else if (key === "context") verdict.removeAttribute("title");

  if (key === "text") {
    const cap = $("#caption");
    cap.classList.remove("checking");
    cap.classList.toggle("flagged", e.status === "flag");
  }
}

function renderJoin(photo, text) {
  if (photo.status === "pass" && text.status === "pass") setJoin("go");
  else if (photo.status === "flag" || text.status === "flag") setJoin("stop");
  else setJoin("hold");
}

function setWhy(items) {
  $("#verdict-why").innerHTML = items.map((it) => (it.n
    ? `<li><span class="n" aria-label="${it.n}단계">${it.n}</span>${esc(it.text)}</li>`
    : `<li class="plain">${esc(it.text)}</li>`)).join("");
}

function renderFinal(e, ctx) {
  const v = $("#verdict");
  v.dataset.verdict = e.verdict;
  v.classList.remove("reveal");
  void v.offsetWidth;
  v.classList.add("reveal");
  const word = { TRUE: "TRUE", FALSE: "FALSE", UNKNOWN: "보류" }[e.verdict] || e.verdict;
  $("#verdict-word").textContent = word;
  if (e.verdict === "TRUE") setWhy([{ text: "세 단계 모두 통과" }]);
  else if (e.verdict === "FALSE") setWhy(e.caught_by.map((n) => ({ n, text: CAUGHT[KEY_OF[n]] })));
  else setWhy((e.unchecked || []).map((n) => ({ n, text: "확인 불가" })));

  const versus = $("#versus");
  if (!ctx.example) { versus.hidden = true; return; }
  const ex = ctx.example;
  const base = ex.baseline && ex.baseline.prediction;
  const judge = (pred, truth) => (pred === truth ? ["ok", "✓", "맞힘"] : ["no", "✗", "틀림"]);
  const cell = (label, value, mark, cls = "", title = "") => `<div class="vs ${cls}"${title ? ` title="${esc(title)}"` : ""}>
      <dt>${label}</dt><dd>${esc(value)}${mark ? `<span class="mark ${mark[0]}" role="img" aria-label="${mark[2]}">${mark[1]}</span>` : ""}</dd></div>`;
  versus.innerHTML = cell("정답", ex.truth, null) +
    cell("제안 모델", word, e.verdict === "UNKNOWN" ? ["na", "–", "판정 보류"] : judge(e.verdict, ex.truth), "ours") +
    (base ? cell("Baseline", base, judge(base, ex.truth), "", "Qwen3-VL-2B") : "");
  versus.hidden = false;
}

/* ---------------- 예시 보여 주기 (평가 때 낸 결과를 그대로 다시 그린다) ---------------- */
async function selectExample(ex) {
  const run = ++state.run;
  state.current = ex;
  markTile(ex.id);
  showNews({ imageUrl: ex.image_url, caption: ex.caption, captionKo: ex.caption_ko, outlet: ex.source,
    tag: RUN_TAG[ex.result_from] || RUN_TAG.evaluation, canRerun: true });
  resetFlow();
  await replay(ex.result, run, { example: ex });
}

async function replay(events, run, ctx) {
  const by = {};
  for (const e of events) if (e.event === "stage") by[e.key] = e;
  const final = events.find((e) => e.event === "final");
  setPending("photo");
  setPending("text");
  await sleep(450);
  if (run !== state.run) return;
  renderStage("photo", by.photo);
  flashCropMark();
  await sleep(550);
  if (run !== state.run) return;
  renderStage("text", by.text);
  await sleep(450);
  if (run !== state.run) return;
  renderJoin(by.photo, by.text);
  if (by.context.status !== "skip") {
    setPending("context");
    await sleep(500);
    if (run !== state.run) return;
  }
  renderStage("context", by.context);
  await sleep(450);
  if (run !== state.run) return;
  renderFinal(final, ctx);
}

/* ---------------- 실시간 분석 ---------------- */
function startLive() {
  resetFlow();
  setPending("photo");
  setPending("text");
}

async function analyzeLive(body, ctx, hooks = {}) {
  const run = ++state.run;
  if (!hooks.onAccept) startLive();
  const reject = (message) => {
    if (run !== state.run) return;
    if (hooks.onReject) hooks.onReject(message);
    else failLive(run, message);
  };
  let resp;
  try {
    resp = await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
  } catch (err) {
    reject("서버에 연결하지 못했어요.");
    return;
  }
  if (!resp.ok) {
    let msg = "분석하지 못했어요.";
    try { msg = (await resp.json()).detail || msg; } catch (e) { /* 그대로 */ }
    reject(msg);
    return;
  }
  if (run !== state.run) { resp.body.cancel().catch(() => {}); return; }
  if (hooks.onAccept) { hooks.onAccept(); startLive(); }

  const got = {};
  let finished = false;
  const handle = (e) => {
    if (e.event === "stage") {
      got[e.key] = e;
      if (e.key === "photo") { renderStage("photo", e); if (e.status !== "error") flashCropMark(); }
      if (e.key === "text") renderStage("text", e);
      if (got.photo && got.text && !got.context && (e.key === "photo" || e.key === "text")) {
        renderJoin(got.photo, got.text);
        if (got.photo.status === "pass" && got.text.status === "pass") setPending("context");
      }
      if (e.key === "context") renderStage("context", e);
    } else if (e.event === "final") {
      finished = true;
      renderFinal(e, ctx);
    } else if (e.event === "update") {
      applyUpdate(e);
    }
  };
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (run !== state.run) { reader.cancel().catch(() => {}); return; }
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        let e;
        try { e = JSON.parse(line); } catch (err) { continue; }
        handle(e);
      }
    }
  } catch (err) {
    if (!finished) failLive(run, "분석이 중간에 끊겼어요.");
    return;
  }
  if (!finished) failLive(run, "분석이 중간에 끊겼어요.");
}

function applyUpdate(e) {
  // 판정 뒤에 도착한 화면용 정보: 지금은 2단계 판단 이유의 한국어 번역
  const ko = e.detail && e.detail.reason_ko;
  const p = e.key === "text" && ko ? $("#stage-text .reason") : null;
  if (!p) return;
  p.textContent = ko;
  p.removeAttribute("lang");
  if (state.reason) state.reason.ko = ko;
  const pop = $("#reason-pop");
  if (pop) { fillReasonPop(pop); placeReasonPop(pop, p); }
}

/* ---------------- 2단계 이유 펼치기 ---------------- */
// 평소엔 2줄만 보이고, 누르면 전체 문장(한국어 + 영어 원문 + 근거)이 그 자리 위에 펼쳐진다.
// 다른 칸을 밀어내지 않게 화면 위에 덮어 띄우고(position: fixed), 다시 누르거나 바깥을 누르거나 Esc로 닫는다.
function fillReasonPop(pop) {
  const r = state.reason;
  const src = r.source;
  const srcText = src && src.title && src.title !== src.dom
    ? `${esc(src.title)}<span class="d">${esc(src.dom)}</span>`
    : src ? esc(src.dom || src.url) : "";
  pop.innerHTML = `<p class="pop-main"${r.ko ? "" : ' lang="en"'}>${esc(r.ko || r.en)}</p>` +
    (r.ko ? `<p class="pop-en" lang="en">${esc(r.en)}</p>` : "") +
    (src ? `<a class="pop-src" href="${esc(src.url)}" target="_blank" rel="noopener noreferrer">${srcText}</a>` : "");
}

function placeReasonPop(pop, p) {
  // 펼친 글이 원래 글자 자리에서 그대로 이어지도록 위치를 맞춘다
  const r = p.getBoundingClientRect();
  const cs = getComputedStyle(pop);
  const dx = parseFloat(cs.paddingLeft) + parseFloat(cs.borderLeftWidth);
  const dy = parseFloat(cs.paddingTop) + parseFloat(cs.borderTopWidth);
  const top = Math.max(8, r.top - dy);
  pop.style.left = `${r.left - dx}px`;
  pop.style.top = `${top}px`;
  pop.style.width = `${r.width + 2 * dx}px`;
  pop.style.maxHeight = `${Math.max(120, window.innerHeight - top - 12)}px`;
}

function openReason() {
  const p = $("#stage-text .reason");
  if (!p || !state.reason) return;
  closeReason();
  const pop = document.createElement("div");
  pop.className = "reason-pop";
  pop.id = "reason-pop";
  pop.setAttribute("role", "region");
  pop.setAttribute("aria-label", "2단계 판단 이유 전체");
  fillReasonPop(pop);
  document.body.appendChild(pop);
  placeReasonPop(pop, p);
  p.setAttribute("aria-expanded", "true");
}

function closeReason() {
  const pop = $("#reason-pop");
  if (pop) pop.remove();
  const p = $("#stage-text .reason");
  if (p) p.setAttribute("aria-expanded", "false");
}

function bindReason() {
  document.addEventListener("click", (ev) => {
    const t = ev.target instanceof Element ? ev.target : null;
    if (t && t.closest("#stage-text .reason")) { $("#reason-pop") ? closeReason() : openReason(); return; }
    const pop = $("#reason-pop");
    if (!pop) return;
    if (t && pop.contains(t) && t.closest("a")) return; // 근거 링크는 그대로 연다
    closeReason();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { closeReason(); return; }
    const t = ev.target instanceof Element ? ev.target : null;
    if (t && t.closest("#stage-text .reason") && (ev.key === "Enter" || ev.key === " ")) {
      ev.preventDefault();
      $("#reason-pop") ? closeReason() : openReason();
    }
  });
  window.addEventListener("resize", closeReason);
  document.addEventListener("scroll", (ev) => {
    const pop = $("#reason-pop");
    if (pop && !(ev.target instanceof Node && pop.contains(ev.target))) closeReason();
  }, true);
}

function failLive(run, message) {
  if (run !== state.run) return;
  for (const key of STAGES) {
    if ($(`#stage-${key}`).dataset.status === "pending") renderStage(key, { status: "error", error: message });
  }
  if ($("#caption")) $("#caption").classList.remove("checking");
  const v = $("#verdict");
  v.dataset.verdict = "error";
  $("#verdict-word").textContent = "";
  setWhy([{ text: message }]);
  $("#versus").hidden = true;
}

function rerun(ex) {
  if (ex === "__upload") { openUpload(); return; }
  showNews({ imageUrl: ex.image_url, caption: ex.caption, captionKo: ex.caption_ko, outlet: ex.source,
    tag: RUN_TAG.now, live: true, canRerun: true });
  analyzeLive({ example_id: ex.id }, { example: ex });
}

/* ---------------- 직접 넣기 ---------------- */
function openUpload() {
  state.run++;
  state.current = "__upload";
  markTile("__upload");
  resetFlow();
  $("#news-empty").hidden = true;
  $("#news-body").hidden = true;
  $("#upload").hidden = false;
  // 보내는 도중에 다른 예시로 넘어갔다 돌아와도 버튼이 '보내는 중'에 멈춰 있지 않게
  $("#submit").textContent = "판별하기";
  $("#submit").disabled = !(state.upload && $("#caption-input").value.trim());
  hint("");
}

function bindUpload() {
  const drop = $("#drop");
  const file = $("#file");
  const caption = $("#caption-input");
  const submit = $("#submit");
  const refresh = () => { submit.disabled = !(state.upload && caption.value.trim()); };
  const take = (f) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) { hint("사진 파일(JPG, PNG)을 넣어 주세요.", true); return; }
    if (f.size > 20 * 1024 * 1024) { hint("사진이 너무 커요 (20MB 이하로 넣어 주세요).", true); return; }
    const reader = new FileReader();
    reader.onload = () => {
      state.upload = reader.result;
      const prev = $("#drop-preview");
      prev.src = reader.result;
      prev.hidden = false;
      $("#drop-text").hidden = true;
      hint("");
      refresh();
    };
    reader.onerror = () => hint("사진을 읽지 못했어요.", true);
    reader.readAsDataURL(f);
  };
  file.addEventListener("change", () => take(file.files[0]));

  // 끌어다 놓기: 직접 넣기 칸 어디에 놓아도 사진은 사진 칸, 글 파일(.txt)은 캡션 칸(덮어쓰기)으로 간다.
  // 사진과 글 파일을 함께 놓으면 둘 다 한 번에 들어간다.
  const form = $("#upload");
  const hasFiles = (ev) => !!ev.dataTransfer && [...ev.dataTransfer.types].includes("Files");
  const isText = (f) => f.type.startsWith("text/") || /\.txt$/i.test(f.name);
  const readText = async (f) => {
    // 메모장은 UTF-8(요즘 기본) 또는 ANSI(CP949)로 저장한다: UTF-8로 안 읽히면 CP949로 다시 읽는다
    const buf = await f.arrayBuffer();
    try { return new TextDecoder("utf-8", { fatal: true }).decode(buf); }
    catch (e) { return new TextDecoder("euc-kr").decode(buf); }
  };
  const takeFiles = async (files) => {
    const list = [...(files || [])];
    const img = list.find((f) => f.type.startsWith("image/"));
    const txt = list.find((f) => !f.type.startsWith("image/") && isText(f));
    if (!img && !txt) { hint("사진(JPG, PNG)이나 글(.txt) 파일을 넣어 주세요.", true); return; }
    if (img) take(img);
    if (txt) {
      try {
        caption.value = (await readText(txt)).replace(/\s+/g, " ").trim().slice(0, caption.maxLength > 0 ? caption.maxLength : 3000);
        if (!img) hint("");
        refresh();
      } catch (e) { hint("글 파일을 읽지 못했어요.", true); }
    }
  };
  const mark = (el) => { drop.classList.toggle("over", el === drop); caption.classList.toggle("over", el === caption); };
  form.addEventListener("dragover", (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    ev.dataTransfer.dropEffect = "copy";
    const t = ev.target instanceof Element ? ev.target : null;
    mark(t && t.closest("#caption-input") ? caption : drop);
  });
  form.addEventListener("dragleave", (ev) => { if (!form.contains(ev.relatedTarget)) mark(null); });
  form.addEventListener("drop", (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    mark(null);
    takeFiles(ev.dataTransfer.files);
  });
  // 칸 밖에 잘못 떨어뜨려도 브라우저가 파일을 새 탭으로 열지 않게 막는다 (글자 끌기는 그대로 둔다)
  window.addEventListener("dragover", (ev) => {
    if (!hasFiles(ev) || ev.defaultPrevented) return;
    ev.preventDefault();
    ev.dataTransfer.dropEffect = "none";
  });
  window.addEventListener("drop", (ev) => { if (hasFiles(ev)) ev.preventDefault(); });
  document.addEventListener("paste", (ev) => {
    if ($("#upload").hidden) return;
    const item = [...((ev.clipboardData || {}).items || [])].find((i) => i.type.startsWith("image/"));
    if (item) take(item.getAsFile());
  });
  caption.addEventListener("input", refresh);
  $("#upload").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const text = caption.value.trim();
    if (!state.upload || !text) return;
    const image = state.upload;
    const restore = () => { submit.textContent = "판별하기"; refresh(); };
    submit.disabled = true;
    submit.textContent = "보내는 중…";
    hint("");
    analyzeLive({ image, caption: text }, {}, {
      onAccept: () => {
        restore();
        state.current = "__upload";
        // 직접 넣은 뉴스는 출처·실시간 표시 없이 '다시 넣기' 버튼만 둔다 (위 사진 줄에서 이미 '직접 넣기'가 골라져 있음)
        showNews({ imageUrl: image, caption: text, live: true, canRerun: "edit" });
      },
      onReject: (message) => { restore(); hint(message, true); },
    });
  });
}

function hint(text, isError) {
  const h = $("#upload-hint");
  h.textContent = text;
  h.className = isError ? "hint error" : "hint";
}

/* ---------------- 성능 비교 (논문 그림·표처럼) ---------------- */
const fmt2 = (x) => Number(x).toFixed(2);
const signed = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}`;

function renderCompare() {
  const p = state.config.profile, b = state.config.baseline;
  const baseName = b.name === "Baseline" ? "Baseline (Qwen3-VL-2B)" : b.name;
  const oursName = `제안 모델 (${p.name})`;
  $("#compare-sub").textContent = `${p.metrics.set || "통일 평가 세트"} (FALSE 80%)`;
  $("#legend").innerHTML = `<li><span class="sw base"></span>${esc(baseName)}</li>` +
    `<li><span class="sw ours"></span>${esc(oursName)}</li>`;

  const names = { base: baseName, ours: oursName };
  const short = { base: "Baseline", ours: oursName };
  renderBars($("#chart-metrics"), METRICS.map(([k, name, dir]) => ({
    label: name, sub: dir === "↓" ? "낮을수록 좋음" : "", base: b.metrics[k], ours: p.metrics[k],
  })), names);
  renderBars($("#chart-types"), TYPES.map((t) => ({
    label: KIND[t], sub: t, base: b.type_accuracy[t], ours: p.type_accuracy[t],
  })), names);

  const cols1 = METRICS.map(([k, name, dir]) => ({ key: k, head: `${name} <span class="arrow">${dir}</span>`, lower: dir === "↓" }));
  $("#table-metrics").innerHTML = resultsTable(cols1, b.always_false, b.metrics, p.metrics, short);
  const cols2 = TYPES.map((t) => ({ key: t, head: KIND[t], lower: false }));
  $("#table-types").innerHTML = resultsTable(cols2, b.always_false_type_accuracy, b.type_accuracy, p.type_accuracy, short);
}

function renderBars(el, groups, names) {
  const ticks = [0, 25, 50, 75, 100];
  el.style.setProperty("--n", groups.length);
  el.innerHTML = `<div class="y-axis" aria-hidden="true">${ticks.map((v) => `<span style="bottom:${v}%">${v}</span>`).join("")}</div>
    <div class="plot">
      ${ticks.map((v) => `<span class="gridline${v === 0 ? " zero" : ""}" style="bottom:${v}%"></span>`).join("")}
      <div class="groups">${groups.map((g, i) => `<div class="group" tabindex="0" role="img" data-i="${i}"
          aria-label="${esc(g.label)}: ${esc(names.ours)} ${fmt2(g.ours)}%, ${esc(names.base)} ${fmt2(g.base)}%">
          <span class="col base" style="height:${g.base}%"></span>
          <span class="col ours" style="height:${g.ours}%"><span class="cap">${Number(g.ours).toFixed(1)}</span></span>
        </div>`).join("")}</div>
    </div>
    <div class="x-labels" aria-hidden="true">${groups.map((g) =>
      `<span>${esc(g.label)}${g.sub ? `<small>${esc(g.sub)}</small>` : ""}</span>`).join("")}</div>`;
  el.querySelectorAll(".group").forEach((node) => {
    const g = groups[Number(node.dataset.i)];
    const show = (x, y) => showTip(x, y, g, names);
    node.addEventListener("pointermove", (ev) => show(ev.clientX, ev.clientY));
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); show(r.right, r.top); });
    node.addEventListener("blur", hideTip);
  });
}

function showTip(x, y, g, names) {
  const tip = $("#tooltip");
  tip.innerHTML = "";
  const title = document.createElement("div");
  title.className = "tt-title";
  title.textContent = g.label;
  tip.appendChild(title);
  for (const [key, color, value] of [["ours", "var(--ours)", g.ours], ["base", "var(--base-mark)", g.base]]) {
    const row = document.createElement("div");
    row.className = "tt-row";
    const k = document.createElement("span");
    k.className = "key";
    k.style.background = color;
    const v = document.createElement("b");
    v.textContent = `${fmt2(value)}%`;
    const n = document.createElement("span");
    n.textContent = names[key];
    row.append(k, v, n);
    tip.appendChild(row);
  }
  tip.hidden = false;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${Math.min(x + pad, window.innerWidth - w - 8)}px`;
  tip.style.top = `${Math.min(y + pad, window.innerHeight - h - 8)}px`;
}

function hideTip() { $("#tooltip").hidden = true; }

function resultsTable(cols, ref, base, ours, names) {
  const best = (c) => {
    const bv = base[c.key], ov = ours[c.key];
    if (Math.abs(bv - ov) < 1e-9) return "";
    return (c.lower ? ov < bv : ov > bv) ? "ours" : "base";
  };
  const cells = (row, who) => cols.map((c) => {
    const v = row[c.key];
    const cls = who && best(c) === who ? ' class="best"' : "";
    return `<td${cls}>${v === undefined || v === null ? "–" : fmt2(v)}</td>`;
  }).join("");
  const head = `<thead><tr><th>모델</th>${cols.map((c) => `<th>${c.head}</th>`).join("")}</tr></thead>`;
  const rows = [
    ref ? `<tr class="ref"><td>항상 FALSE (참고)</td>${cells(ref, null)}</tr>` : "",
    `<tr><td>${esc(names.base)}</td>${cells(base, "base")}</tr>`,
    `<tr class="ours"><td>${esc(names.ours)}</td>${cells(ours, "ours")}</tr>`,
    `<tr class="delta"><td>차이 (Δ)</td>${cols.map((c) => `<td>${signed(ours[c.key] - base[c.key])}</td>`).join("")}</tr>`,
  ].join("");
  return `${head}<tbody>${rows}</tbody>`;
}

init();
