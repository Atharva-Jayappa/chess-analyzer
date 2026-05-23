// chess-analyzer SPA. Vanilla JS. No framework, no build.

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const STAGES = [
  ["ingest",         "Fetching games"],
  ["engine_pool",    "Starting engines"],
  ["detect_pruning", "Detecting pruning errors"],
  ["detect_horizon", "Detecting horizon errors"],
  ["detect_plan",    "Detecting plan drift"],
  ["aggregate",      "Aggregating patterns"],
  ["coach",          "Coaching"],
  ["render",         "Rendering report"],
];

const SCORE_HELP = {
  pruning:            "How often you dismissed a strong move that the engine prefers. 100 = rarely; 0 = often, with large eval gaps.",
  horizon:            "How often your moves looked good at shallow calculation but tanked deeper. Tracks your effective calculation horizon.",
  planning:           "Coherence of your middlegame plans. Drops when you shuffle pieces, miss standard pawn breaks, or drift eval over 5+ moves without tactics.",
  time_mgmt:          "How well your errors avoid the time extremes. Penalizes blunders made in <5s (autopilot) and >2min (calc breakdown).",
  opening_transition: "How smoothly you bridge from book to original play. 100 = post-book error rate matches your overall rate; lower means you spike right after theory ends.",
  resourcefulness:    "Conversions from winning positions + holds from losing ones. Based on sustained eval windows and the final eval.",
};

const SCORE_LABEL = {
  pruning: "Pruning",
  horizon: "Horizon",
  planning: "Planning",
  time_mgmt: "Time Mgmt",
  opening_transition: "Opening transition",
  resourcefulness: "Resourcefulness",
};

// ---------- view routing ----------
function showView(name) {
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  $$(".navlink").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  if (name === "jobs") loadJobs();
}
$$(".navlink").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));

// ---------- coach toggle ----------
$("#coach-toggle").addEventListener("change", (e) => {
  $("#coach-fields").classList.toggle("hidden", !e.target.checked);
});

// ---------- cost chip ----------
async function refreshCost() {
  try {
    const r = await fetch("/api/cost");
    const j = await r.json();
    const cost = j.cost_usd || 0;
    $("#costchip").textContent = `$${cost.toFixed(4)}`;
    $("#costchip").title = `${j.runs ?? 0} runs · ${j.total_tokens?.toLocaleString() ?? 0} tokens`;
  } catch {}
}
refreshCost();
setInterval(refreshCost, 15000);

// ---------- analyze form ----------
const form = $("#analyze-form");
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#form-msg").textContent = "";
  const fd = new FormData(form);
  const body = {
    source: fd.get("source"),
    user: fd.get("user").trim(),
    max_games: Number(fd.get("max_games")),
    color: null,
    time_class: fd.get("time_class") || null,
    coach: fd.get("coach") === "on",
    openrouter_api_key: fd.get("openrouter_api_key") || null,
    openrouter_model: fd.get("openrouter_model") || null,
  };
  if (!body.user) { $("#form-msg").textContent = "Username required."; return; }
  const r = await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { $("#form-msg").textContent = `HTTP ${r.status}: ${await r.text()}`; return; }
  const { job_id } = await r.json();
  startWatchingJob(job_id, body.user);
});

// ---------- status / polling ----------
let pollTimer = null;
let activeJob = null;
let jobStartMs = 0;

function startWatchingJob(jobId, user) {
  activeJob = jobId;
  jobStartMs = Date.now();
  $("#status-user").textContent = user;
  renderStageList(null);
  $("#stage-label").textContent = "Queued";
  $("#stage-bar").style.width = "0%";
  $("#overall-bar").style.width = "0%";
  $("#stage-detail").textContent = "";
  $("#eta").textContent = "";
  showView("status");
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(() => pollJob(jobId), 1200);
  pollJob(jobId);
}

function renderStageList(currentStage, doneStages = new Set()) {
  const ul = $("#stagelist");
  ul.innerHTML = "";
  for (const [key, label] of STAGES) {
    const li = document.createElement("li");
    const isDone = doneStages.has(key);
    const isActive = key === currentStage;
    if (isDone) li.className = "done";
    if (isActive) li.className = "active";
    li.innerHTML = `<span class="name">${label}</span><span class="muted small">${isDone ? "✓" : isActive ? "…" : ""}</span>`;
    ul.appendChild(li);
  }
}

async function pollJob(jobId) {
  let job;
  try {
    const r = await fetch(`/api/jobs/${jobId}`);
    if (!r.ok) throw new Error(await r.text());
    job = await r.json();
  } catch (e) {
    $("#stage-detail").textContent = `Poll error: ${e.message}`;
    return;
  }
  $("#stage-label").textContent = job.stage_label || job.stage;
  $("#stage-bar").style.width = `${(job.stage_progress || 0) * 100}%`;
  $("#overall-bar").style.width = `${(job.overall_progress || 0) * 100}%`;
  const done = new Set();
  for (const [key] of STAGES) { if (key === job.stage) break; done.add(key); }
  renderStageList(job.stage, done);
  const elapsed = (Date.now() - jobStartMs) / 1000;
  if (job.overall_progress > 0.02 && job.overall_progress < 1) {
    const total = elapsed / job.overall_progress;
    const remaining = Math.max(0, total - elapsed);
    $("#eta").textContent = `~${formatDuration(remaining)} remaining (${formatDuration(elapsed)} elapsed)`;
  } else { $("#eta").textContent = `${formatDuration(elapsed)} elapsed`; }
  if (job.games_count) {
    $("#stage-detail").textContent = `${job.games_count} games · ${job.errors_count} errors so far`;
  }
  if (job.stage === "done") { clearInterval(pollTimer); pollTimer = null; loadReport(jobId); refreshCost(); }
  else if (job.stage === "error") { clearInterval(pollTimer); pollTimer = null; $("#stage-detail").textContent = job.error || "unknown error"; }
  else if (job.stage === "cancelled") { clearInterval(pollTimer); pollTimer = null; }
}

$("#cancel-btn").addEventListener("click", async () => {
  if (!activeJob) return;
  await fetch(`/api/jobs/${activeJob}/cancel`, { method: "POST" });
});

function formatDuration(s) {
  if (s < 60) return `${s.toFixed(0)}s`;
  const m = Math.floor(s / 60);
  const r = Math.round(s % 60);
  return `${m}m${r ? ` ${r}s` : ""}`;
}

// ---------- report rendering ----------
let currentJobId = null;

async function loadReport(jobId) {
  currentJobId = jobId;
  const r = await fetch(`/api/reports/${jobId}`);
  if (!r.ok) {
    showView("status");
    $("#stage-detail").textContent = `report fetch failed: ${r.status}`;
    return;
  }
  const data = await r.json();
  renderReport(jobId, data);
  const errs = await fetch(`/api/reports/${jobId}/errors`).then((x) => x.json());
  renderErrorAppendix(errs);
  $("#rpt-md-link").href = `/api/reports/${jobId}/markdown`;
  $("#rpt-md-link").download = `chess-report-${data.user}.md`;
  showView("report");
}

function renderReport(jobId, data) {
  $("#rpt-title").textContent = `Report — ${data.user}`;
  const usagePart = data.usage
    ? ` · LLM: ${data.usage.calls} calls, ${data.usage.total_tokens.toLocaleString()} tok, $${(data.usage.cost_usd || 0).toFixed(4)}`
    : "";
  $("#rpt-meta").textContent = `${data.games_analyzed} games from ${data.source} · ${data.errors_count} errors${usagePart}`;

  // Score-help expander.
  const help = $("#scores-help");
  help.innerHTML = `<dl>${Object.keys(SCORE_LABEL).map((k) =>
    `<dt>${SCORE_LABEL[k]}</dt><dd>${SCORE_HELP[k]}</dd>`).join("")}</dl>`;

  // Scorecard.
  const sg = $("#scoregrid");
  sg.innerHTML = "";
  const sc = data.scorecard || {};
  for (const [key, label] of Object.entries(SCORE_LABEL)) {
    const v = sc[key] ?? 0;
    const klass = v >= 70 ? "good" : v >= 40 ? "mid" : "bad";
    const tile = document.createElement("div");
    tile.className = "scoretile";
    tile.title = SCORE_HELP[key];
    tile.innerHTML = `
      <div class="name">${label}</div>
      <div class="value score-${klass}">${v.toFixed(0)}</div>
      <div class="bar"><div class="score-${klass}-bg" style="width:${v}%"></div></div>
    `;
    sg.appendChild(tile);
  }

  // Patterns.
  window.__report = data;
  const failed = (data.patterns || []).filter((p) => p.coaching_status && p.coaching_status !== "ok" && p.coaching_status !== "skipped").length;
  const retry = $("#recoach-btn");
  if (failed > 0) {
    retry.textContent = `Retry coaching (${failed} pending)`;
    retry.classList.remove("hidden");
  } else {
    retry.classList.add("hidden");
  }

  const pp = $("#patterns");
  pp.innerHTML = "";
  if (!data.patterns?.length) {
    pp.innerHTML = `<p class="muted">No recurring patterns found in this batch.</p>`;
  }
  for (let i = 0; i < data.patterns.length; i++) {
    const p = data.patterns[i];
    const el = document.createElement("details");
    el.className = "pattern";
    if (i === 0) el.open = true;
    const sev = (p.mean_severity_cp / 100).toFixed(2);
    const status = p.coaching_status || "pending";
    const statusBadge = status === "ok" ? "" : `<span class="status ${status}">${status.replace(/_/g, " ")}</span>`;
    el.innerHTML = `
      <summary>
        <span class="rank">${i + 1}.</span>
        <div>
          <div class="pname">${escapeHtml(p.name)}${statusBadge}</div>
          <div class="pmeta">freq ${p.frequency} · mean ${sev > 0 ? "+" : ""}${sev} pawns</div>
        </div>
        <div class="pchips">
          <span class="chip t-${p.error_type}">${p.error_type}</span>
        </div>
      </summary>
      <div class="pattern-body">
        ${p.coaching_error ? `<p class="coaching-error">⚠ ${escapeHtml(p.coaching_error.slice(0, 240))}</p>` : ""}
        ${p.misconception ? `<p><span class="lbl">Misconception</span>${escapeHtml(p.misconception)}</p>` : `<p class="muted small">No coaching commentary${status !== "ok" ? ` — ${status.replace(/_/g, " ")}` : ""}.</p>`}
        ${p.drill ? `<p><span class="lbl">Drill</span>${escapeHtml(p.drill)}</p>` : ""}
        <div class="pattern-examples" id="examples-${p.pattern_id}"></div>
      </div>
    `;
    pp.appendChild(el);
  }
}

function renderErrorAppendix(errs) {
  window.__errors = errs;
  // Fill pattern examples with rep errors (now with both played + best arrows).
  for (const p of (window.__report?.patterns || [])) {
    const container = document.getElementById(`examples-${p.pattern_id}`);
    if (!container) continue;
    const reps = p.representative_error_ids
      .map((id) => errs.find((e) => e.error_id === id))
      .filter(Boolean)
      .slice(0, 3);
    container.innerHTML = reps.map((e) => exampleHtml(e)).join("");
  }
  renderErrorList();
}

function bestMoveOf(e) {
  if (e.type === "pruning") return e.best_move_uci || null;
  if (e.type === "horizon") return (e.refutation_pv && e.refutation_pv[0]) || null;
  return null;
}

function bestSanOf(e) {
  if (e.type === "pruning") return e.best_move_san || null;
  if (e.type === "horizon") return (e.refutation_pv && e.refutation_pv[0]) || null;
  return null;
}

function evalsOf(e) {
  if (e.type === "pruning") return { mine: e.played_eval_cp, best: e.best_eval_cp, gap: e.eval_gap_cp };
  if (e.type === "horizon") {
    const ds = Object.keys(e.eval_curve_cp || {}).map(Number).sort((a, b) => a - b);
    const shallow = e.eval_curve_cp[ds[0]];
    const deep = e.eval_curve_cp[ds[ds.length - 1]];
    return { mine: shallow, best: deep, gap: e.horizon_drop_cp };
  }
  return { mine: 0, best: 0, gap: e.eval_drift_cp || 0 };
}

function pawns(cp) { return (cp / 100).toFixed(2); }

function exampleHtml(e) {
  const fen = encodeURIComponent(e.ctx.fen_before);
  const mine = encodeURIComponent(e.ctx.my_move_uci);
  const best = bestMoveOf(e);
  const bestParam = best ? `&best=${encodeURIComponent(best)}` : "";
  const flipped = e.ctx.side === "black" ? "&flipped=true" : "";
  const lich = `https://lichess.org/analysis/standard/${e.ctx.fen_before.replace(/ /g, "_")}`;
  const ev = evalsOf(e);
  const captionForType = e.type === "horizon"
    ? `<span class="mine">${escapeHtml(e.ctx.my_move_san)} ${ev.mine != null ? `(${pawns(ev.mine)}@shallow)` : ""}</span>
       <span class="best">${best ? `refuted by ${escapeHtml(bestSanOf(e))}` : ""} ${ev.best != null ? `(${pawns(ev.best)}@deep)` : ""}</span>`
    : `<span class="mine">${escapeHtml(e.ctx.my_move_san)} ${ev.mine != null ? `(${pawns(ev.mine)})` : ""}</span>
       <span class="best">${best ? `best: ${escapeHtml(bestSanOf(e))} (${pawns(ev.best)})` : ""}</span>`;
  return `
    <div class="example">
      <a href="${lich}" target="_blank" rel="noopener">
        <img src="/api/board?fen=${fen}&move=${mine}${bestParam}&size=220${flipped}" alt="position">
      </a>
      <div class="moves">${captionForType}</div>
      <span class="gap">gap ${pawns(Math.abs(ev.gap || 0))} pawns · move ${e.ctx.move_number} · ${e.ctx.side}</span>
    </div>
  `;
}

function renderErrorList() {
  const errs = window.__errors || [];
  const q = ($("#err-filter").value || "").toLowerCase();
  const tf = $("#err-type-filter").value;
  const filtered = errs.filter((e) => {
    if (tf && e.type !== tf) return false;
    if (!q) return true;
    const hay = `${e.type} ${e.ctx.my_move_san} ${e.ctx.motif} ${e.ctx.structure || ""}`.toLowerCase();
    return hay.includes(q);
  });
  $("#err-count").textContent = `${filtered.length} / ${errs.length} shown`;
  const list = $("#errors-list");
  list.innerHTML = "";
  for (const e of filtered.slice(0, 120)) {
    const fen = encodeURIComponent(e.ctx.fen_before);
    const mine = encodeURIComponent(e.ctx.my_move_uci);
    const best = bestMoveOf(e);
    const bestParam = best ? `&best=${encodeURIComponent(best)}` : "";
    const flipped = e.ctx.side === "black" ? "&flipped=true" : "";
    const lich = `https://lichess.org/analysis/standard/${e.ctx.fen_before.replace(/ /g, "_")}`;
    const ev = evalsOf(e);
    const card = document.createElement("div");
    card.className = "err-card";
    card.innerHTML = `
      <div class="head">
        <span class="chips"><span class="chip t-${e.type}">${e.type}</span>${e.ctx.motif !== "none" ? `<span class="chip">${e.ctx.motif}</span>` : ""}</span>
        <span class="muted">${Math.abs(ev.gap || 0)}cp</span>
      </div>
      <a href="${lich}" target="_blank" rel="noopener"><img src="/api/board?fen=${fen}&move=${mine}${bestParam}&size=240${flipped}" alt="pos"></a>
      <div class="play"><span style="color:var(--bad)">${escapeHtml(e.ctx.my_move_san)}</span>${best ? ` <span class="muted">vs</span> <span style="color:var(--good)">${escapeHtml(bestSanOf(e))}</span>` : ""}</div>
      <a href="${lich}" target="_blank" rel="noopener">analyse on Lichess →</a>
    `;
    list.appendChild(card);
  }
  if (filtered.length > 120) {
    const more = document.createElement("p");
    more.className = "muted small";
    more.textContent = `… ${filtered.length - 120} more not shown. Refine the filter.`;
    list.appendChild(more);
  }
}
$("#err-filter").addEventListener("input", renderErrorList);
$("#err-type-filter").addEventListener("change", renderErrorList);

// ---------- score help toggle ----------
$("#scores-help-toggle").addEventListener("click", () => {
  const h = $("#scores-help");
  const hidden = h.classList.toggle("hidden");
  $("#scores-help-toggle").textContent = hidden ? "What do these mean?" : "Hide explanations";
});

// ---------- retry coaching ----------
$("#recoach-btn").addEventListener("click", async () => {
  if (!currentJobId) return;
  const btn = $("#recoach-btn");
  btn.disabled = true; btn.textContent = "Retrying…";
  try {
    const r = await fetch(`/api/jobs/${currentJobId}/coach/retry`, { method: "POST" });
    if (!r.ok) throw new Error(await r.text());
    await loadReport(currentJobId);
    refreshCost();
  } catch (e) {
    btn.textContent = `Failed: ${e.message.slice(0, 80)}`;
  } finally {
    btn.disabled = false;
  }
});

// ---------- jobs view ----------
async function loadJobs() {
  const r = await fetch("/api/jobs");
  const jobs = await r.json();
  const tbody = $("#joblist tbody");
  tbody.innerHTML = "";
  for (const j of jobs) {
    const tr = document.createElement("tr");
    if (j.stage === "done") tr.classList.add("clickable");
    const stageClass = j.stage === "done" ? "done" : j.stage === "error" ? "error" : (j.stage !== "queued" && j.stage !== "cancelled") ? "running" : "";
    tr.innerHTML = `
      <td class="muted"><code>${j.job_id}</code></td>
      <td>${escapeHtml(j.request.user)}</td>
      <td>${j.request.source}</td>
      <td><span class="stage-pill ${stageClass}">${escapeHtml(j.stage_label)}</span></td>
      <td>${j.errors_count}</td>
      <td class="muted small">${j.created_at}</td>
      <td>${j.stage === "done" ? `<a href="#" data-job="${j.job_id}" class="ghost openrpt">Open</a>` : ""}</td>
    `;
    if (j.stage === "done") {
      tr.querySelector(".openrpt").addEventListener("click", (e) => { e.preventDefault(); loadReport(j.job_id); });
    } else if (!["error", "cancelled"].includes(j.stage)) {
      tr.addEventListener("click", () => startWatchingJob(j.job_id, j.request.user));
    }
    tbody.appendChild(tr);
  }
}

$("#rpt-new").addEventListener("click", () => showView("form"));

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ===================== STORY MODE =====================
//
// Pieces the report into a Spotify-Wrapped-style narrative: one prominent
// claim per slide, with arrow keys / next button to advance.

let storySlides = [];
let storyIndex = 0;

function buildStorySlides(data, errs) {
  const slides = [];
  const sc = data.scorecard || {};
  const pats = data.patterns || [];
  const errCount = data.errors_count || 0;
  const games = data.games_analyzed || 0;

  // 1. Headline.
  slides.push({
    kicker: "Your report",
    body: `
      <h1>${games} games. ${errCount} disagreements with the engine.</h1>
      <p class="lede">Let's walk through the patterns. ${pats.length} clusters worth your attention.</p>
    `,
  });

  // 2. Worst scorecard dimension.
  const dims = Object.entries(SCORE_LABEL).map(([k, label]) => [k, label, sc[k] ?? 100]);
  dims.sort((a, b) => a[2] - b[2]);
  const [worstKey, worstLabel, worstVal] = dims[0];
  const worstKlass = worstVal >= 70 ? "good" : worstVal >= 40 ? "mid" : "bad";
  slides.push({
    kicker: "Your biggest leak",
    body: `
      <div class="kicker">${worstLabel}</div>
      <div class="big ${worstKlass}">${worstVal.toFixed(0)}<span style="font-size:24px;color:var(--muted)">/100</span></div>
      <p class="lede">${SCORE_HELP[worstKey]}</p>
    `,
  });

  // 3..N. Top 3 patterns each get a slide (or 2 if coached).
  for (let i = 0; i < Math.min(3, pats.length); i++) {
    const p = pats[i];
    const reps = p.representative_error_ids.map((id) => errs.find((e) => e.error_id === id)).filter(Boolean);
    const ex = reps[0];
    slides.push({
      kicker: `Pattern #${i + 1} of ${pats.length}`,
      body: `
        <h1>${escapeHtml(p.name)}</h1>
        <p class="lede">Happened <strong>${p.frequency}</strong> times in this batch. Mean cost: <strong>${(p.mean_severity_cp / 100).toFixed(2)} pawns</strong>.</p>
        ${ex ? `<div class="board-row">
          <img src="/api/board?fen=${encodeURIComponent(ex.ctx.fen_before)}&move=${encodeURIComponent(ex.ctx.my_move_uci)}${bestMoveOf(ex) ? `&best=${encodeURIComponent(bestMoveOf(ex))}` : ""}${ex.ctx.side === "black" ? "&flipped=true" : ""}&size=320">
          <div class="moves">
            <div><span style="color:var(--bad)">You: ${escapeHtml(ex.ctx.my_move_san)}</span></div>
            ${bestSanOf(ex) ? `<div><span style="color:var(--good)">Best: ${escapeHtml(bestSanOf(ex))}</span></div>` : ""}
          </div>
        </div>` : ""}
      `,
    });
    if (p.misconception || p.drill) {
      slides.push({
        kicker: `Coaching · pattern #${i + 1}`,
        body: `
          ${p.misconception ? `<div class="kicker">Misconception</div><p class="quote">${escapeHtml(p.misconception)}</p>` : ""}
          ${p.drill ? `<div class="kicker" style="margin-top:16px">Drill</div><p class="quote">${escapeHtml(p.drill)}</p>` : ""}
        `,
      });
    }
  }

  // Final slide.
  slides.push({
    kicker: "Take it from here",
    body: `
      <h1>That's the picture.</h1>
      <p class="lede">Save the report, pick one pattern to drill this week, and re-run after 20 more games to track movement.</p>
      <div style="margin-top:18px; display:flex; gap:8px;">
        <a class="ghost" href="${$("#rpt-md-link").href}" download>Download .md</a>
        <button class="ghost" onclick="exitStory()">Back to dashboard</button>
      </div>
    `,
  });

  return slides;
}

function showStory(index) {
  storyIndex = Math.max(0, Math.min(storySlides.length - 1, index));
  const s = storySlides[storyIndex];
  const slide = $("#story-slide");
  slide.style.animation = "none";
  // Force reflow to restart the animation.
  void slide.offsetWidth;
  slide.style.animation = "";
  slide.innerHTML = `<div class="kicker">${s.kicker}</div>${s.body}`;
  $("#story-counter").textContent = `${storyIndex + 1} / ${storySlides.length}`;
  $("#story-prev").disabled = storyIndex === 0;
  $("#story-next").textContent = storyIndex === storySlides.length - 1 ? "Done ✓" : "Next →";
  // Progress dots.
  const prog = $("#story-progress");
  prog.innerHTML = "";
  for (let i = 0; i < storySlides.length; i++) {
    const span = document.createElement("span");
    if (i < storyIndex) span.className = "done";
    if (i === storyIndex) span.className = "active";
    prog.appendChild(span);
  }
}

function nextStorySlide() {
  if (storyIndex === storySlides.length - 1) { exitStory(); return; }
  showStory(storyIndex + 1);
}

function exitStory() {
  $("#view-story").classList.remove("active");
  showView("report");
}

$("#rpt-story").addEventListener("click", () => {
  if (!window.__report || !window.__errors) return;
  storySlides = buildStorySlides(window.__report, window.__errors);
  showStory(0);
  $$(".view").forEach((v) => v.classList.remove("active"));
  $("#view-story").classList.add("active");
});

$("#story-prev").addEventListener("click", () => showStory(storyIndex - 1));
$("#story-next").addEventListener("click", nextStorySlide);
$("#story-exit").addEventListener("click", exitStory);
document.addEventListener("keydown", (e) => {
  if (!$("#view-story").classList.contains("active")) return;
  if (e.key === "ArrowRight" || e.key === " ") { e.preventDefault(); nextStorySlide(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); showStory(storyIndex - 1); }
  else if (e.key === "Escape") exitStory();
});
