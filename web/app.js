"use strict";
// K or J? front end — talks to web_app.py on this computer only.

const $ = (id) => document.getElementById(id);
const app = $("app");
const MIN_ANALYSIS_MS = 1100;        // long enough to show the five crops the model looks at
const CROP_NAMES = ["가운데", "왼쪽 위", "오른쪽 위", "왼쪽 아래", "오른쪽 아래"];
const NAMES = { korea: "한국", japan: "일본" };

let info = null;                     // web/model_info.json
const items = [];                    // { id, name, url, w, h, status, result, error, mark }
let currentId = null;
let view = "photo";
const queue = [];
let busy = false;

/* ── helpers ─────────────────────────────────── */
const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (el.hidden = true), 5200);
}

const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;

function countUp(el, to, { digits = 1, suffix = "%", from = 0, ms = 900 } = {}) {
  cancelAnimationFrame(el._raf);
  if (REDUCED_MOTION) { el.textContent = to.toFixed(digits) + suffix; return; }
  const start = performance.now();
  const step = (now) => {
    const t = Math.max(0, Math.min(1, (now - start) / ms));   // rAF time can be a little before start
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = (from + (to - from) * eased).toFixed(digits) + suffix;
    if (t < 1) el._raf = requestAnimationFrame(step);
  };
  el._raf = requestAnimationFrame(step);
}

function emblem(kind) {
  if (kind === "korea") {
    return `<svg viewBox="-12 -12 24 24"><circle r="11.5" fill="#fff" stroke="#e4e8ef" stroke-width=".5"/>
      <g transform="rotate(-33.7)"><circle r="8" fill="#0047a0"/>
      <path d="M8 0A8 8 0 0 0-8 0A4 4 0 0 0 0 0A4 4 0 0 1 8 0Z" fill="#cd2e3a"/></g></svg>`;
  }
  if (kind === "japan") {
    return `<svg viewBox="-12 -12 24 24"><circle r="11.5" fill="#fff" stroke="#e4e8ef" stroke-width=".5"/>
      <circle r="6.2" fill="#bc002d"/></svg>`;
  }
  return "";
}

/* ── model info (accuracy, calibration, drawer) ─ */
async function loadInfo() {
  try {
    info = await (await fetch("model_info.json")).json();
  } catch {
    toast("모델 정보(model_info.json)를 읽지 못했어요. 판정은 그대로 됩니다.");
    return;
  }
  $("chipAcc").textContent = pct(info.accuracy.all.acc);
  renderBands(null);
  renderDrawer();
}

function bandOf(confidence) {
  return info?.bands.find((b) => confidence >= b.min && confidence < b.max + 1e-9) ?? null;
}

function renderBands(active) {
  if (!info) return;
  $("bands").innerHTML = info.bands
    .map((b) => `
      <li class="band ${b === active ? "active" : ""}">
        <span class="lab">${b.label}</span>
        <span class="bar"><i style="width:${b.acc * 100}%"></i></span>
        <span class="val"><b>${pct(b.acc)}</b><small>${b.n}장 중 ${b.correct}장</small></span>
      </li>`)
    .join("");
  if (!active) {
    $("trustAcc").textContent = pct(info.accuracy.all.acc);
    $("trustDesc").textContent = `테스트 사진 ${info.accuracy.all.n}장 전체 정답률이에요. 확신할수록 더 잘 맞혀요`;
  }
}

function renderTrust(confidence) {
  const band = bandOf(confidence);
  renderBands(band);
  if (!band) return;
  countUp($("trustAcc"), band.acc * 100, { from: 0, ms: 800 });
  $("trustDesc").textContent = `테스트 사진 중 확신도가 ${band.label} 구간이던 ${band.n}장에서 ${band.correct}장을 맞혔어요`;
}

function renderDrawer() {
  const a = info.accuracy;
  const t = info.train, s = info.test;
  const row = (label, cls, d) =>
    `<tr><td><span class="flag ${cls}"></span>${label}</td><td>${d.online}</td><td>${d.own}</td><td><b>${d.total}</b></td></tr>`;
  $("drawerBody").innerHTML = `
    <section class="d-sec">
      <h3>모델</h3>
      <div class="d-model">
        <span class="pill strong">${info.model.name}</span>
        <span class="pill">${info.model.pretrained} 사전학습</span>
        <span class="pill">입력 ${info.model.image_size}px</span>
        ${info.model.tta ? '<span class="pill">TTA · 5조각 평균</span>' : ""}
      </div>
    </section>
    <section class="d-sec">
      <h3>테스트 정확도 (학습에 쓰지 않은 사진)</h3>
      <div class="d-big">
        <div class="stat hero"><b>${pct(a.all.acc)}</b><span>전체 ${a.all.n}장 중 ${a.all.correct}장</span></div>
        <div class="stat"><b style="color:var(--kr)">${pct(a.korea.acc)}</b><span>한국 ${a.korea.n}장 중 ${a.korea.correct}장</span></div>
        <div class="stat"><b style="color:var(--jp)">${pct(a.japan.acc)}</b><span>일본 ${a.japan.n}장 중 ${a.japan.correct}장</span></div>
      </div>
      <p class="d-note">온라인 사진 ${a.online.n}장 <b>${pct(a.online.acc)}</b> · 직접 찍은 휴대폰 사진 ${a.own.n}장 <b>${pct(a.own.acc)}</b></p>
    </section>
    <section class="d-sec">
      <h3>데이터 (장)</h3>
      <table class="d-table">
        <thead><tr><th>구분</th><th>온라인 수집</th><th>직접 찍은 사진</th><th>합계</th></tr></thead>
        <tbody>
          ${row("학습 · 한국", "kr", t.korea)}${row("학습 · 일본", "jp", t.japan)}
          ${row("테스트 · 한국", "kr", s.korea)}${row("테스트 · 일본", "jp", s.japan)}
        </tbody>
      </table>
      <p class="d-note">온라인 사진은 위키미디어 공용(CC 라이선스). 같은 사진은 해시로 제거했고, 직접 찍은 사진은 학습·테스트를 장소 단위로 나눴어요.</p>
    </section>
    <section class="d-sec">
      <h3>정확도를 올린 과정 (온라인 테스트 200장)</h3>
      <ol class="steps">
        ${info.steps.map((st) => `
          <li class="step">
            <span class="s-lab">${st.label}<small>${st.detail}</small></span>
            <span class="s-val">${pct(st.acc)}</span>
            <span class="s-bar"><i style="width:${st.acc * 100}%"></i></span>
          </li>`).join("")}
      </ol>
      <p class="d-note">실험 결과는 시드 3개 평균, 앱 모델은 그중 검증 정확도가 가장 높은 1개예요.</p>
    </section>
    <section class="d-sec">
      <h3>개인정보</h3>
      <p class="d-note">사진은 이 컴퓨터(127.0.0.1) 안에서만 분석되고, 어디에도 저장하거나 보내지 않아요.</p>
    </section>`;
}

function openDrawer(open) {
  $("drawer").classList.toggle("open", open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("drawerVeil").hidden = !open;
  if (open) $("drawerClose").focus();
}

/* ── view switching ──────────────────────────── */
function placePill() {
  const btn = document.querySelector('#viewSeg button[aria-selected="true"]');
  const pill = document.querySelector(".seg-pill");
  pill.style.left = `${btn.offsetLeft}px`;
  pill.style.width = `${btn.offsetWidth}px`;
}

function setView(next) {
  const item = current();
  if (next === "cam" && !(item && item.result)) return;
  view = next;
  document.querySelectorAll("#viewSeg button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === view)));
  placePill();
  $("photoWrap").hidden = view !== "photo";
  $("camWrap").hidden = view !== "cam";
  $("viewer").classList.toggle("cam", view === "cam");
  app.classList.toggle("cam-view", view === "cam");
}

/* ── crop boxes over the photo ───────────────── */
function cropBoxes(w, h) {
  const crop = info?.model.image_size ?? 320;
  const resize = info?.model.resize_size ?? 366;
  const side = (crop * Math.min(w, h)) / resize;
  const fx = side / w, fy = side / h;
  return [
    [(1 - fx) / 2, (1 - fy) / 2], [0, 0], [1 - fx, 0], [0, 1 - fy], [1 - fx, 1 - fy],
  ].map(([x, y], i) => ({ x, y, w: fx, h: fy, name: CROP_NAMES[i] }));
}

function drawBoxes(item, mode) {
  const layer = $("boxes");
  layer.innerHTML = "";
  if (!item.w) return [];
  const boxes = cropBoxes(item.w, item.h);
  const shown = mode === "result" ? boxes.slice(0, 1) : boxes;
  return shown.map((b, i) => {
    const el = document.createElement("div");
    el.className = `box ${["center", "tl", "tr", "bl", "br"][i]} ${mode === "result" ? "done on" : ""}`;
    Object.assign(el.style, { left: `${b.x * 100}%`, top: `${b.y * 100}%`, width: `${b.w * 100}%`, height: `${b.h * 100}%` });
    el.innerHTML = `<span class="tag">${mode === "result" ? "히트맵 영역 · 모델 입력 가운데" : `${i + 1} · ${b.name}`}</span>`;
    layer.appendChild(el);
    return el;
  });
}

async function animateBoxes(item) {
  const els = drawBoxes(item, "scan");
  const tta = info?.model.tta ?? true;
  const list = tta ? els : els.slice(0, 1);
  for (let i = 0; i < list.length; i++) {
    if (current() !== item || item.status !== "loading") return;
    list[i].classList.add("on");
    $("statusText").textContent = tta ? `${list.length}곳으로 나눠 보는 중… ${i + 1}/${list.length}` : "분석 중…";
    await sleep(170);
  }
}

/* ── rendering ───────────────────────────────── */
function current() {
  return items.find((i) => i.id === currentId) ?? null;
}

function renderVerdict(item) {
  const v = $("verdict");
  v.classList.toggle("loading", item?.status === "loading");
  if (!item || item.status !== "done") {
    v.removeAttribute("data-result");
    $("emblem").innerHTML = "";
    $("vCountry").textContent = item?.status === "error" ? "분석 실패" : item ? "분석 중" : "대기 중";
    $("vSub").textContent = item?.status === "error" ? item.error : item ? "잠시만요" : "사진을 넣으면 여기에 결과가 나와요";
    $("vTime").textContent = "";
    $("pKr").textContent = "–";
    $("pJp").textContent = "–";
    $("knob").style.left = "50%";
    renderBands(null);
    return;
  }
  const r = item.result;
  v.removeAttribute("data-result");
  void v.offsetWidth;                                  // restart the pop animation
  v.dataset.result = r.predicted;
  $("emblem").innerHTML = emblem(r.predicted);
  $("vCountry").textContent = NAMES[r.predicted];
  $("vSub").innerHTML = `확신도 <b>${pct(r.confidence)}</b>`;
  $("vTime").textContent = `분석 ${r.seconds.toFixed(2)}초`;
  countUp($("pKr"), r.scores.korea * 100);
  countUp($("pJp"), r.scores.japan * 100);
  $("knob").style.left = `${r.scores.japan * 100}%`;
  renderTrust(r.confidence);
}

function renderStage(item) {
  const has = Boolean(item);
  $("drop").hidden = has;
  $("viewer").hidden = !has;
  $("status").hidden = !(item && item.status === "loading");
  app.dataset.state = !item ? "idle" : item.status === "loading" ? "loading" : "result";
  document.querySelector('#viewSeg [data-view="cam"]').disabled = !(item && item.result);
  if (!item) {
    $("meta").textContent = "사진은 이 노트북 밖으로 나가지 않아요 · 로컬에서만 분석";
    setView("photo");
    return;
  }
  if ($("photo").dataset.id !== String(item.id)) {
    $("photo").src = item.url;
    $("photo").dataset.id = String(item.id);
  }
  $("meta").innerHTML = `<b>${escapeHtml(item.name)}</b>${item.w ? ` · ${item.w}×${item.h}` : ""}`;
  if (item.result) {
    $("camCrop").src = item.result.crop;
    $("camHeat").src = item.result.heat;
    drawBoxes(item, "result");
  } else if (item.status !== "loading") {
    $("boxes").innerHTML = "";
  }
  if (!item.result && view === "cam") setView("photo");
}

function show(id) {
  currentId = id;
  const item = current();
  renderStage(item);
  renderVerdict(item);
  renderHistory();
}

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

/* ── history & demo score ────────────────────── */
function renderHistory() {
  const list = $("histList");
  $("histEmpty").hidden = items.length > 0;
  list.innerHTML = "";
  for (const item of [...items].reverse()) {
    const li = document.createElement("li");
    li.className = `hist-item ${item.id === currentId ? "current" : ""} ${item.status === "error" ? "err" : ""}`;
    li.tabIndex = 0;
    let tag = "";
    if (item.status === "done") {
      const kind = item.result.predicted;
      tag = `<span class="hist-tag ${kind}">${NAMES[kind]} ${pct(item.result.confidence, 0)}</span>`;
    } else if (item.status === "error") {
      tag = `<span class="hist-tag">실패</span>`;
    }
    li.innerHTML = `
      <div class="hist-thumb">
        <img src="${item.url}" alt="">
        ${item.status === "loading" || item.status === "queued" ? '<div class="pending"><span class="spinner"></span></div>' : ""}
        ${tag}
      </div>
      <div class="hist-row">
        <button type="button" class="mark-btn ok ${item.mark === true ? "on" : ""}" data-mark="ok" title="맞았어요" ${item.status !== "done" ? "disabled" : ""}>✓</button>
        <button type="button" class="mark-btn no ${item.mark === false ? "on" : ""}" data-mark="no" title="틀렸어요" ${item.status !== "done" ? "disabled" : ""}>✗</button>
      </div>`;
    li.addEventListener("click", (e) => {
      const mark = e.target.closest("[data-mark]");
      if (mark) {
        const value = mark.dataset.mark === "ok";
        item.mark = item.mark === value ? null : value;
        renderHistory();
        return;
      }
      show(item.id);
    });
    li.addEventListener("keydown", (e) => { if (e.key === "Enter") show(item.id); });
    list.appendChild(li);
  }
  const marked = items.filter((i) => i.mark !== null && i.mark !== undefined);
  const ok = marked.filter((i) => i.mark).length;
  $("demoScore").textContent = `${ok} / ${marked.length}`;
  $("demoPct").textContent = marked.length ? pct(ok / marked.length, 0) : "";
}

/* ── analysis ────────────────────────────────── */
function isHeic(file) {
  return /\.(heic|heif)$/i.test(file.name) || /heic|heif/i.test(file.type);
}

function addFiles(fileList) {
  const files = [...fileList].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|gif|heic|heif)$/i.test(f.name));
  if (!files.length) { toast("사진 파일을 넣어 주세요 (JPG · PNG · WebP)."); return; }
  for (const file of files) {
    if (isHeic(file)) { toast("아이폰 HEIC 사진은 열 수 없어요. JPG로 바꾸거나 카카오톡 등으로 보낸 사진을 넣어 주세요."); continue; }
    const item = { id: Date.now() + Math.random(), name: file.name || "붙여넣은 사진", url: URL.createObjectURL(file),
                   file, status: "queued", result: null, mark: null };
    items.push(item);
    queue.push(item);
  }
  renderHistory();
  pump();
}

async function pump() {
  if (busy) return;
  busy = true;
  while (queue.length) await analyze(queue.shift());
  busy = false;
}

function imageSize(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve([img.naturalWidth, img.naturalHeight]);
    img.onerror = () => resolve([0, 0]);
    img.src = url;
  });
}

async function analyze(item) {
  item.status = "loading";
  [item.w, item.h] = await imageSize(item.url);
  setView("photo");
  show(item.id);
  const started = performance.now();
  const boxes = animateBoxes(item);
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": item.file.type || "application/octet-stream" },
      body: item.file,
    });
    const data = await res.json().catch(() => ({ error: "서버 응답을 읽지 못했어요." }));
    if (!res.ok || data.error) throw new Error(data.error || `오류 ${res.status}`);
    await boxes;
    await sleep(Math.max(0, MIN_ANALYSIS_MS - (performance.now() - started)));
    item.result = data;
    item.status = "done";
  } catch (err) {
    item.status = "error";
    item.error = err.message.includes("Failed to fetch")
      ? "앱 서버가 꺼져 있어요. '사진 테스트' 실행 창이 열려 있는지 확인해 주세요."
      : err.message;
    toast(item.error);
  }
  delete item.file;
  if (currentId === item.id) show(item.id); else renderHistory();
}

/* ── events ──────────────────────────────────── */
$("openBtn").addEventListener("click", () => $("fileInput").click());
$("drop").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
$("heatRange").addEventListener("input", (e) => ($("camHeat").style.opacity = e.target.value / 100));
$("camHeat").style.opacity = $("heatRange").value / 100;
document.querySelectorAll("#viewSeg button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
$("infoBtn").addEventListener("click", () => openDrawer(true));
$("drawerClose").addEventListener("click", () => openDrawer(false));
$("drawerVeil").addEventListener("click", () => openDrawer(false));
$("clearBtn").addEventListener("click", () => {
  if (busy) { toast("분석이 끝난 뒤에 비울 수 있어요."); return; }
  items.splice(0).forEach((i) => URL.revokeObjectURL(i.url));
  show(null);
});

let dragDepth = 0;
window.addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files")) { dragDepth++; $("dropVeil").hidden = false; } });
window.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $("dropVeil").hidden = true; });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  $("dropVeil").hidden = true;
  if (e.dataTransfer?.files.length) addFiles(e.dataTransfer.files);
});
window.addEventListener("paste", (e) => {
  const files = [...(e.clipboardData?.files ?? [])];
  if (files.length) addFiles(files);
});
window.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches("input, textarea")) return;
  if (e.key === "Escape") openDrawer(false);
  if (e.key === "o" || e.key === "O") $("fileInput").click();
  if (e.key === "v" || e.key === "V") setView(view === "photo" ? "cam" : "photo");
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    const i = items.findIndex((it) => it.id === currentId);
    const next = items[i + (e.key === "ArrowRight" ? 1 : -1)];
    if (next) show(next.id);
  }
});
window.addEventListener("resize", placePill);

loadInfo().then(() => { show(null); requestAnimationFrame(placePill); });
