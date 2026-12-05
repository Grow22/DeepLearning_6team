/* 뉴스 진위 판별 시연 화면 (빌드 도구 없이 그대로 동작) */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, REDUCED ? 0 : ms));

// 화면 문구는 여기 한곳에 모아 둔다
const KIND = { TT: "진짜 뉴스", TT_x: "맥락 불일치", TF: "거짓 글", FT: "AI 사진", FF: "둘 다 가짜" };
const KIND_LONG = {
  TT: "진짜 사진 + 사실인 글", TT_x: "진짜 사진 + 다른 사건의 글", TF: "진짜 사진 + 거짓 글",
  FT: "AI 사진 + 사실인 글", FF: "AI 사진 + 거짓 글",
};
const STAGE_TEXT = {
  photo: { pass: "진짜 사진", flag: "AI가 만든 사진", why: "AI가 만든 사진으로 보여요" },
  text: { pass: "사실인 글", flag: "사실과 다른 글", why: "글 내용이 사실과 달라요" },
  context: { pass: "같은 사건", flag: "다른 사건", why: "사진과 글이 다른 사건이에요" },
};
const STAGE_IDLE = {
  photo: "사진이 AI가 만든 것인지 봐요.",
  text: "웹에서 원래 기사를 찾아 글이 사실인지 봐요.",
  context: "사진과 글이 같은 사건을 말하는지 봐요.",
};
const CLAUDE_SAID = { TRUE: "사실", FALSE: "거짓", INSUFFICIENT: "근거 부족" };
const METRICS = [
  ["accuracy", "정확도", ""],
  ["false_precision", "False 정밀도", "FALSE라고 한 것 중 실제로 가짜인 비율"],
  ["false_recall", "False 재현율", "가짜 뉴스를 잡아낸 비율"],
  ["false_f1", "False F1", "정밀도와 재현율의 조화 평균"],
  ["balanced_accuracy", "Balanced Accuracy", "진짜·가짜를 같은 무게로 본 정확도"],
  ["fpr", "정상 뉴스 오탐률", "진짜 뉴스를 가짜로 판정한 비율, 낮을수록 좋아요"],
];
const TYPES = ["TT", "TT_x", "TF", "FT", "FF"];

const state = { config: null, examples: [], current: null, run: 0, upload: null, cropBox: null };

/* ---------------- 시작 ---------------- */
async function init() {
  bindTabs();
  bindUpload();
  $("#rerun").addEventListener("click", () => state.current && rerunExample(state.current));
  window.addEventListener("resize", fitPhoto);
  if ("ResizeObserver" in window) new ResizeObserver(fitPhoto).observe($("#photo"));
  try {
    state.config = await (await fetch("/api/config")).json();
    const ex = await (await fetch("/api/examples")).json();
    state.examples = ex.examples || [];
    renderHeader();
    renderIdleHints();
    renderStrip(ex.hint);
    renderCompare();
    pollModels();
  } catch (err) {
    $("#model-name").textContent = "서버에 연결하지 못했어요";
  }
}

function renderIdleHints() {
  for (const key of ["photo", "text", "context"]) $(`#stage-${key} [data-field="extra"]`).textContent = STAGE_IDLE[key];
}

function renderHeader() {
  const p = state.config.profile;
  $("#model-name").textContent = `${p.name} 모델`;
  $("#model-chip").title = p.summary || "";
  for (const key of ["photo", "text", "context"]) {
    $(`#stage-${key} [data-field="model"]`).textContent = p[key].model;
  }
}

async function pollModels() {
  const live = state.config.live;
  const el = $("#model-status");
  if (live.models_error) {
    el.dataset.state = "error";
    el.textContent = "모델을 불러오지 못했어요";
    el.title = live.models_error;
    return;
  }
  if (live.models_ready) {
    el.dataset.state = "ready";
    el.textContent = live.api_key ? "실시간 분석 가능" : "실시간 분석 가능 (2단계는 API 키 필요)";
    return;
  }
  el.dataset.state = "loading";
  el.textContent = "모델 준비 중";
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
    b.innerHTML = `<span class="tile-thumb"><img alt="" loading="lazy"></span>
      <span class="tile-kind"></span><span class="tile-outlet"></span>`;
    $("img", b).src = ex.image_url;
    $(".tile-kind", b).textContent = KIND[ex.kind] || ex.kind;
    $(".tile-outlet", b).textContent = ex.source;
    b.setAttribute("aria-label", `${KIND[ex.kind] || ex.kind} 예시 (${ex.source})`);
    b.addEventListener("click", () => selectExample(ex));
    strip.appendChild(b);
  }
  const add = document.createElement("button");
  add.type = "button";
  add.className = "tile tile-add";
  add.dataset.id = "__upload";
  add.setAttribute("role", "listitem");
  add.innerHTML = `<span class="tile-thumb" aria-hidden="true">+</span><span class="tile-kind">직접 넣기</span>
    <span class="tile-outlet">사진과 글</span>`;
  add.addEventListener("click", openUpload);
  strip.appendChild(add);
  if (!state.examples.length && hint) $(".empty-sub").textContent = hint;
}

function markTile(id) {
  document.querySelectorAll(".tile").forEach((t) => t.setAttribute("aria-current", String(t.dataset.id === id)));
}

/* ---------------- 뉴스 한 건 ---------------- */
function showNews({ imageUrl, caption, captionKo, outlet, note, canRerun }) {
  $("#news-empty").hidden = true;
  $("#upload").hidden = true;
  $("#news-body").hidden = false;
  const img = $("#photo-img");
  $("#crop-mark").hidden = true;
  img.style.width = img.style.height = "0px";
  img.onload = fitPhoto;
  img.src = imageUrl;
  img.alt = caption;
  $("#caption-text").textContent = caption;
  $("#caption").className = "caption";
  $("#caption-ko").textContent = captionKo || "";
  $("#caption-ko").hidden = !captionKo;
  $("#outlet").textContent = outlet || "";
  $("#result-note").textContent = note || "";
  const rerun = $("#rerun");
  rerun.hidden = !canRerun;
  rerun.textContent = canRerun === "edit" ? "다시 넣기" : "실시간으로 다시 분석";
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
  mark.classList.toggle("small", side * scale < 110);  // 칸이 작으면 이름표는 숨긴다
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

/* ---------------- 판정 흐름도 ---------------- */
function resetFlow() {
  for (const key of ["photo", "text", "context"]) {
    const el = $(`#stage-${key}`);
    el.dataset.status = "idle";
    $('[data-field="verdict"]', el).textContent = "대기 중";
    $('[data-field="meter"]', el).hidden = true;
    $('[data-field="extra"]', el).textContent = STAGE_IDLE[key];
  }
  $("#join").dataset.state = "idle";
  $("#join-text").textContent = "1·2단계를 모두 통과하면 3단계로";
  const v = $("#verdict");
  v.dataset.verdict = "none";
  $("#verdict-word").textContent = "";
  $("#verdict-title").textContent = "최종 판정이 여기에 나와요";
  $("#verdict-why").textContent = "";
  $("#versus").hidden = true;
  $("#versus-note").hidden = true;
  $("#crop-mark").dataset.show = "0";
  $("#crop-mark").hidden = true;
  state.cropBox = null;
}

function setPending(key) {
  const el = $(`#stage-${key}`);
  el.dataset.status = "pending";
  $('[data-field="verdict"]', el).innerHTML = '<span class="spinner" aria-hidden="true"></span>확인 중';
  if (key === "text") $("#caption").classList.add("checking");
}

function fmtAi(v) { return v >= 0.01 ? v.toFixed(3) : v.toPrecision(3); }
const clamp01 = (x) => Math.max(0, Math.min(1, x));

function meterSpec(key, score, thr) {
  if (key === "photo") {
    const pos = (v) => clamp01((Math.log10(Math.max(v, 1e-6)) + 6) / 6);
    return { pos: pos(score), thr: pos(thr), zone: "right", ends: ["진짜 쪽", "AI 쪽"],
      label: "AI 점수", value: fmtAi(score), rule: `기준 ${fmtAi(thr)} 이상이면 AI` };
  }
  if (key === "text") {
    return { pos: clamp01(score), thr: clamp01(thr), zone: "right", ends: ["사실 쪽", "거짓 쪽"],
      label: "거짓일 확률", value: `${Math.round(score * 100)}%`, rule: `기준 ${Math.round(thr * 100)}% 이상이면 거짓` };
  }
  const lo = -0.05, hi = 0.45;
  const pos = (v) => clamp01((v - lo) / (hi - lo));
  return { pos: pos(score), thr: pos(thr), zone: "left", ends: ["다른 사건 쪽", "같은 사건 쪽"],
    label: "사진–글 유사도", value: score.toFixed(3), rule: `기준 ${thr.toFixed(3)}보다 낮으면 다른 사건` };
}

function renderMeter(el, key, score, thr) {
  const m = meterSpec(key, score, thr);
  const zone = m.zone === "right"
    ? `<span class="meter-zone right" style="left:${m.thr * 100}%"></span>`
    : `<span class="meter-zone left" style="width:${m.thr * 100}%"></span>`;
  el.innerHTML = `<div class="meter-track">${zone}<span class="meter-tick" style="left:${m.thr * 100}%"></span>
      <span class="meter-dot"></span></div>
    <div class="meter-ends"><span>${m.ends[0]}</span><span>${m.ends[1]}</span></div>
    <div class="meter-nums"><span>${m.label} <b>${m.value}</b></span><span class="thr">${m.rule}</span></div>`;
  el.hidden = false;
  const dot = $(".meter-dot", el);
  requestAnimationFrame(() => requestAnimationFrame(() => { dot.style.left = `${m.pos * 100}%`; }));
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function domainOf(url) {
  try { return new URL(url).hostname.replace(/^www\./, ""); } catch (e) { return ""; }
}

function renderStage(key, e, ctx = {}) {
  const el = $(`#stage-${key}`);
  el.dataset.status = e.status;
  const verdict = $('[data-field="verdict"]', el);
  const meter = $('[data-field="meter"]', el);
  const extra = $('[data-field="extra"]', el);
  if (e.model) $('[data-field="model"]', el).textContent = e.model;
  meter.hidden = true;
  extra.innerHTML = "";

  if (e.status === "pass" || e.status === "flag") {
    const icon = e.status === "pass" ? "✓" : "!";
    verdict.innerHTML = `<span class="icon" aria-hidden="true">${icon}</span>${STAGE_TEXT[key][e.status]}`;
    renderMeter(meter, key, e.score, e.threshold);
  } else if (e.status === "skip") {
    verdict.textContent = "보지 않았어요";
    extra.textContent = ctx.skipReason || "1·2단계에서 이미 걸려서 맥락은 보지 않아요.";
  } else if (e.status === "error") {
    verdict.innerHTML = '<span class="icon" aria-hidden="true">?</span>확인 못 함';
    extra.innerHTML = `<p class="error-text">${esc(e.error || "알 수 없는 오류")}</p>`;
  }

  const d = e.detail || {};
  if (key === "photo" && d.crop && (e.status === "pass" || e.status === "flag")) {
    state.cropBox = d.box || null;
    const note = d.box && d.box.mode === "texture"
      ? "모델은 사진에서 세부가 가장 많은 256×256을 봐요. 줄이지 않고 잘라서 형식·크기로 맞히는 꼼수는 막아요."
      : "모델은 사진 가운데 256×256만 봐요. 파일 형식·크기 차이로 맞히는 꼼수를 막으려고요.";
    extra.innerHTML = `<div class="crop-row"><img alt="1단계 모델에 들어간 256×256 부분" src="${d.crop}">
      <p>${note}</p></div>`;
  }
  if (key === "text" && (e.status === "pass" || e.status === "flag")) {
    const said = CLAUDE_SAID[d.verdict] ? `<span class="claude-said">Claude 판단: ${CLAUDE_SAID[d.verdict]}` +
      (d.searches ? `, 웹 검색 ${d.searches}번` : "") + "</span>" : "";
    const reason = d.reason
      ? `<p class="reason" title="${esc(d.reason)}"${d.reason_ko ? "" : ' lang="en"'}>${esc(d.reason_ko || d.reason)}</p>`
      : "";
    const sources = (d.sources || []).slice(0, 2).map((s) => {
      const dom = domainOf(s.url), title = s.title || dom;
      return `<li><a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(title)}</a>` +
        (title === dom ? "" : `<span class="domain">${esc(dom)}</span>`) + "</li>";
    }).join("");
    extra.innerHTML = said + reason + (sources ? `<ul class="sources" aria-label="찾은 근거">${sources}</ul>` : "");
  }
  if (key === "context" && (e.status === "pass" || e.status === "flag")) {
    extra.textContent = "CLIP이 원본 사진과 글을 같은 공간에 놓고 얼마나 가까운지 재요.";
  }

  if (key === "text") {
    const cap = $("#caption");
    cap.classList.remove("checking");
    cap.classList.toggle("flagged", e.status === "flag");
  }
}

function renderJoin(photo, text) {
  const join = $("#join");
  if (photo.status === "pass" && text.status === "pass") {
    join.dataset.state = "go";
    $("#join-text").textContent = "1·2단계 통과, 3단계로";
  } else if (photo.status === "flag" || text.status === "flag") {
    join.dataset.state = "stop";
    $("#join-text").textContent = "1·2단계에서 걸림, 3단계는 건너뜀";
  } else {
    join.dataset.state = "hold";
    $("#join-text").textContent = "확인하지 못한 단계가 있어 3단계는 건너뜀";
  }
}

function renderFinal(e, ctx) {
  const v = $("#verdict");
  v.dataset.verdict = e.verdict;
  v.classList.remove("reveal");
  void v.offsetWidth;
  v.classList.add("reveal");
  const word = { TRUE: "TRUE", FALSE: "FALSE", UNKNOWN: "보류" }[e.verdict] || e.verdict;
  $("#verdict-word").textContent = word;
  const titles = { TRUE: "믿을 수 있는 뉴스예요", FALSE: "허위 정보로 판정했어요", UNKNOWN: "판정을 끝내지 못했어요" };
  $("#verdict-title").textContent = titles[e.verdict] || "";
  const keyOf = { 1: "photo", 2: "text", 3: "context" };
  let why = "";
  if (e.verdict === "FALSE") why = e.caught_by.map((n) => `${n}단계: ${STAGE_TEXT[keyOf[n]].why}`).join(" / ");
  else if (e.verdict === "TRUE") why = "사진, 글, 맥락을 모두 통과했어요.";
  else why = `${(e.unchecked || []).join("·")}단계를 확인하지 못했어요. 인터넷과 API 키를 확인해 주세요.`;
  $("#verdict-why").textContent = why;

  const versus = $("#versus");
  const cell = (label, value, mark, cls = "") => `<div class="vs ${cls}"><dt>${label}</dt>` +
    `<dd class="val">${esc(value)}</dd><dd class="mark ${mark[0]}">${esc(mark[1])}</dd></div>`;
  const judge = (pred, truth) => (pred === truth ? ["ok", "맞혔어요"] : ["no", "틀렸어요"]);
  if (ctx.example) {
    const ex = ctx.example;
    const b = ex.baseline && ex.baseline.prediction;
    versus.innerHTML = cell("정답", ex.truth, ["na", KIND_LONG[ex.kind] || ""]) +
      cell("우리 모델", word, e.verdict === "UNKNOWN" ? ["na", "판정 보류"] : judge(e.verdict, ex.truth)) +
      (b ? cell("Baseline (Qwen)", b, judge(b, ex.truth)) : "");
  } else {
    versus.innerHTML = "";
  }
  $("#versus-note").hidden = Boolean(ctx.example);
  versus.hidden = !ctx.example;
}

/* ---------------- 예시 보여 주기 ---------------- */
async function selectExample(ex) {
  const run = ++state.run;
  state.current = ex;
  markTile(ex.id);
  showNews({ imageUrl: ex.image_url, caption: ex.caption, captionKo: ex.caption_ko,
    outlet: ex.source ? `${ex.source} 뉴스` : "",
    note: ex.result_from === "live" ? "미리 실시간으로 돌려 둔 결과예요." : "통일 평가 때 낸 결과 그대로예요.",
    canRerun: true });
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
  renderStage("photo", by.photo, ctx);
  flashCropMark();
  await sleep(550);
  if (run !== state.run) return;
  renderStage("text", by.text, ctx);
  await sleep(450);
  if (run !== state.run) return;
  renderJoin(by.photo, by.text);
  if (by.context.status !== "skip") {
    setPending("context");
    await sleep(500);
    if (run !== state.run) return;
  }
  renderStage("context", by.context, ctx);
  await sleep(450);
  if (run !== state.run) return;
  renderFinal(final, ctx);
}

/* ---------------- 실시간 분석 ---------------- */
async function analyzeLive(body, ctx) {
  const run = ++state.run;
  resetFlow();
  setPending("photo");
  setPending("text");
  const got = {};
  let resp;
  try {
    resp = await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
  } catch (err) {
    failLive(run, "서버에 연결하지 못했어요. 시연 프로그램이 켜져 있는지 확인해 주세요.");
    return;
  }
  if (!resp.ok) {
    let msg = "분석하지 못했어요.";
    try { msg = (await resp.json()).detail || msg; } catch (e) { /* 그대로 */ }
    failLive(run, msg);
    return;
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (run !== state.run) { reader.cancel(); return; }
    buf += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      const e = JSON.parse(line);
      if (e.event === "stage") {
        got[e.key] = e;
        if (e.key === "photo") { renderStage("photo", e, ctx); if (e.status !== "error") flashCropMark(); }
        if (e.key === "text") renderStage("text", e, ctx);
        if (got.photo && got.text && !got.context) {
          renderJoin(got.photo, got.text);
          if (got.photo.status === "pass" && got.text.status === "pass") setPending("context");
        }
        if (e.key === "context") {
          const reason = got.photo.status === "flag" || got.text.status === "flag" ? undefined
            : "확인하지 못한 단계가 있어 맥락은 보지 않았어요.";
          renderStage("context", e, { ...ctx, skipReason: reason });
        }
      } else if (e.event === "final") {
        renderFinal(e, ctx);
      } else if (e.event === "update") {
        applyUpdate(e);
      }
    }
  }
}

function applyUpdate(e) {
  // 판정 뒤에 도착한 화면용 정보: 지금은 2단계 판단 이유의 한국어 번역
  const ko = e.detail && e.detail.reason_ko;
  const p = e.key === "text" && ko ? $("#stage-text .reason") : null;
  if (!p) return;
  p.title = p.textContent;
  p.textContent = ko;
  p.removeAttribute("lang");
}

function failLive(run, message) {
  if (run !== state.run) return;
  resetFlow();
  const v = $("#verdict");
  v.dataset.verdict = "UNKNOWN";
  $("#verdict-word").textContent = "보류";
  $("#verdict-title").textContent = "분석하지 못했어요";
  $("#verdict-why").textContent = message;
}

function rerunExample(ex) {
  if (ex === "__upload") { openUpload(); return; }
  showNews({ imageUrl: ex.image_url, caption: ex.caption, captionKo: ex.caption_ko,
    outlet: ex.source ? `${ex.source} 뉴스` : "", note: "방금 실시간으로 분석한 결과예요.", canRerun: true });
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
  $("#upload-hint").className = "hint";
  $("#upload-hint").textContent = "영어 기사 문장일수록 2단계 검색이 정확해요.";
}

function bindUpload() {
  const drop = $("#drop");
  const file = $("#file");
  const caption = $("#caption-input");
  const refresh = () => { $("#submit").disabled = !(state.upload && caption.value.trim()); };
  const take = (f) => {
    if (!f || !f.type.startsWith("image/")) { hint("사진 파일(JPG, PNG)을 넣어 주세요.", true); return; }
    if (f.size > 20 * 1024 * 1024) { hint("사진이 너무 커요 (20MB 이하로 넣어 주세요).", true); return; }
    const reader = new FileReader();
    reader.onload = () => {
      state.upload = reader.result;
      const prev = $("#drop-preview");
      prev.src = reader.result;
      prev.hidden = false;
      $("#drop-text").hidden = true;
      refresh();
    };
    reader.readAsDataURL(f);
  };
  file.addEventListener("change", () => take(file.files[0]));
  drop.addEventListener("dragover", (ev) => { ev.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (ev) => { ev.preventDefault(); drop.classList.remove("over"); take(ev.dataTransfer.files[0]); });
  document.addEventListener("paste", (ev) => {
    if ($("#upload").hidden) return;
    const item = [...(ev.clipboardData || {}).items || []].find((i) => i.type.startsWith("image/"));
    if (item) take(item.getAsFile());
  });
  caption.addEventListener("input", refresh);
  $("#upload").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const text = caption.value.trim();
    if (!state.upload || !text) return;
    showNews({ imageUrl: state.upload, caption: text, outlet: "직접 넣은 뉴스",
      note: "실시간으로 분석한 결과예요.", canRerun: "edit" });
    state.current = "__upload";
    analyzeLive({ image: state.upload, caption: text }, {});
  });
}

function hint(text, isError) {
  const h = $("#upload-hint");
  h.textContent = text;
  h.className = isError ? "hint error" : "hint";
}

/* ---------------- 성능 비교 ---------------- */
function renderCompare() {
  const p = state.config.profile, b = state.config.baseline;
  const ours = p.metrics, base = b.metrics, ref = b.always_false;
  const d = (k) => ours[k] - base[k];
  $("#compare-lead").innerHTML =
    `정확도는 <b>${base.accuracy.toFixed(1)}% → ${ours.accuracy.toFixed(1)}%</b>, ` +
    `진짜 뉴스를 가짜로 판정한 비율은 <b>${base.fpr.toFixed(1)}% → ${ours.fpr.toFixed(1)}%</b>로 바뀌었어요.`;
  const legend = `<li><span class="sw base"></span>Baseline (${esc(b.name === "Baseline" ? "Qwen3-VL-2B" : b.name)})</li>
    <li><span class="sw ours"></span>우리 모델 (${esc(p.name)})</li><li><span class="sw ref"></span>전부 FALSE라고 했을 때</li>`;
  $("#legend1").innerHTML = legend;
  $("#legend2").innerHTML = legend;
  $("#chart-metrics").innerHTML = METRICS.map(([k, name, sub]) =>
    dumbbellRow(name, sub, base[k], ours[k], ref[k], k === "fpr")).join("") + scaleRow();
  $("#chart-metrics").setAttribute("aria-label", "지표별 Baseline과 우리 모델 비교");
  const bt = b.type_accuracy, ot = p.type_accuracy, rt = b.always_false_type_accuracy || {};
  $("#chart-types").innerHTML = TYPES.map((t) =>
    dumbbellRow(KIND[t], KIND_LONG[t], bt[t], ot[t], rt[t], false)).join("") + scaleRow();
  $("#chart-types").setAttribute("aria-label", "뉴스 종류별 정확도 비교");
  bindTooltips();

  const head = `<tr><th>지표</th><th>Baseline</th><th>우리 모델</th><th>차이</th><th>전부 FALSE</th></tr>`;
  const rowsM = METRICS.map(([k, name]) => `<tr><td>${name}</td><td>${base[k].toFixed(2)}%</td>
    <td>${ours[k].toFixed(2)}%</td><td>${signed(d(k))}</td><td>${ref[k].toFixed(2)}%</td></tr>`).join("");
  const rowsT = TYPES.map((t) => `<tr><td>${KIND[t]} 정확도</td><td>${bt[t].toFixed(2)}%</td><td>${ot[t].toFixed(2)}%</td>
    <td>${signed(ot[t] - bt[t])}</td><td>${(rt[t] ?? 0).toFixed(2)}%</td></tr>`).join("");
  $("#metric-table").innerHTML = `<table>${head}${rowsM}${rowsT}</table>`;
  $("#compare-note").textContent = "가짜 뉴스가 5문항 중 4문항이라 전부 FALSE라고만 답해도 정확도 80%, False F1 88.9%가 나와요. " +
    "그래서 진짜 뉴스를 가짜로 판정한 비율과 Balanced Accuracy를 함께 봐요. " +
    `수치: ${p.metrics.set || "통일 평가 세트"}, 기준값은 모두 validation에서 정했어요.`;
}

function signed(x) { return `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(1)}%p`; }

function dumbbellRow(name, sub, b, o, r, lowerBetter) {
  const lo = Math.min(b, o), hi = Math.max(b, o);
  const better = lowerBetter ? o < b : o > b;
  const same = Math.abs(o - b) < 0.05;
  const refTick = r === undefined || r === null ? ""
    : `<span class="db-ref" style="left:${r}%" data-tip="전부 FALSE라고 했을 때 ${r.toFixed(1)}%"></span>`;
  return `<div class="db-row">
    <div class="db-label">${esc(name)}${sub ? `<small>${esc(sub)}</small>` : ""}</div>
    <div class="db-plot">
      <span class="db-axis"></span>
      <span class="db-link" style="left:${lo}%;width:${hi - lo}%"></span>
      ${refTick}
      <span class="db-dot base" style="left:${b}%" data-tip="Baseline ${b.toFixed(2)}%"></span>
      <span class="db-dot ours" style="left:${o}%" data-tip="우리 모델 ${o.toFixed(2)}%"></span>
      <span class="db-val" style="left:${b}%">${b.toFixed(1)}</span>
      <span class="db-val ours" style="left:${o}%">${o.toFixed(1)}</span>
    </div>
    <div class="db-delta ${same ? "" : better ? "good" : "bad"}">${signed(o - b)}</div>
  </div>`;
}

function scaleRow() {
  const ticks = [0, 25, 50, 75, 100].map((v) => `<span style="left:${v}%">${v}%</span>`).join("");
  return `<div class="db-row" aria-hidden="true"><div></div><div class="db-axis-labels">${ticks}</div><div></div></div>`;
}

function bindTooltips() {
  const tip = $("#tooltip");
  document.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mouseenter", () => { tip.textContent = el.dataset.tip; tip.hidden = false; });
    el.addEventListener("mousemove", (ev) => { tip.style.left = `${ev.clientX + 12}px`; tip.style.top = `${ev.clientY + 12}px`; });
    el.addEventListener("mouseleave", () => { tip.hidden = true; });
  });
}

init();
