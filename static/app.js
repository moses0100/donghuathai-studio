/* DonghuaThai Studio — Frontend SPA Logic (Vanilla JS + SSE) */

const state = {
  settings: null,
  presets: [],
  voices: [],
  ttsEngines: [],
  emotions: [],
  jobs: [],
  currentJobId: null,
  currentJob: null,
  currentGlossary: null,
  isRunning: false,
  sse: null,
  sourceMode: "url", // 'url' | 'upload'
  inspectedEntriesCount: 1,
  subPage: 1,
  subPageSize: 80,
};

const STATUS_LABELS = {
  CREATED: ["สร้างใหม่", "bg-slate-800 text-slate-300"],
  INGESTING: ["กำลังโหลดสื่อ", "bg-sky-900/70 text-sky-300"],
  SEPARATING: ["กำลังแยกเสียง BGM/SFX", "bg-emerald-900/70 text-emerald-300"],
  ASR_RUNNING: ["กำลังถอดเสียง ASR", "bg-cyan-900/70 text-cyan-300"],
  GLOSSARY_EXTRACTING: ["กำลังสกัดคลังศัพท์", "bg-violet-900/70 text-violet-300"],
  AWAITING_GLOSSARY: ["รอตรวจคลังศัพท์", "bg-amber-900/70 text-amber-300"],
  TRANSLATING: ["กำลังแปลไทย", "bg-indigo-900/70 text-indigo-300"],
  AWAITING_REVIEW: ["พร้อมตรวจแก้ซับ", "bg-teal-900/70 text-teal-300"],
  DUBBING: ["กำลังเจนเสียงพากย์", "bg-purple-900/70 text-purple-300"],
  MIXING: ["กำลังมิกซ์เสียง/วิดีโอ", "bg-fuchsia-900/70 text-fuchsia-300"],
  COMPLETED: ["เสร็จสมบูรณ์", "bg-emerald-900/70 text-emerald-300"],
  PAUSED: ["หยุดพักชั่วคราว", "bg-amber-950 text-amber-400"],
  FAILED: ["เกิดข้อผิดพลาด", "bg-rose-950 text-rose-400"],
};

// ------------------------------------------------------------------
// Utilities
// ------------------------------------------------------------------

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatMs(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const rem = ms % 1000;
  const pad = (n, d = 2) => String(n).padStart(d, "0");
  return `${pad(h)}:${pad(m)}:${pad(sec)}.${pad(rem, 3)}`;
}

function toast(msg, type = "info") {
  const colors = {
    info: "bg-slate-800 border-slate-700 text-slate-100",
    success: "bg-emerald-900/90 border-emerald-700 text-emerald-100",
    error: "bg-rose-900/90 border-rose-700 text-rose-100",
  };
  const el = document.createElement("div");
  el.className = `px-4 py-2.5 rounded-lg border text-xs shadow-lg ${colors[type] || colors.info}`;
  el.textContent = msg;
  $("toastBox").appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res;
}

// ------------------------------------------------------------------
// Initialization & Settings
// ------------------------------------------------------------------

async function init() {
  bindEvents();
  await loadSettings();
  await refreshJobList();
}

async function loadSettings() {
  try {
    const data = await apiFetch("/api/settings");
    state.settings = data.settings;
    state.presets = data.presets || [];
    state.voices = data.voices || [];
    state.ttsEngines = data.tts_engines || [];
    state.emotions = data.emotions || [];

    // System badges
    const ff = data.system?.ffmpeg;
    const dm = data.system?.demucs;
    const dev = data.system?.detected_device || "cpu";
    $("sysBadges").innerHTML = `
      <span class="px-2 py-0.5 rounded-full ${ff?.ffmpeg_ok ? "bg-emerald-950 text-emerald-400" : "bg-rose-950 text-rose-400"}">
        FFmpeg: ${ff?.ffmpeg_ok ? "พร้อม" : "ไม่พบ"}
      </span>
      <span class="px-2 py-0.5 rounded-full ${dm?.available ? "bg-emerald-950 text-emerald-400" : "bg-amber-950 text-amber-300"}">
        Demucs: ${dm?.available ? dm.device.toUpperCase() : "ยังไม่ติดตั้ง"}
      </span>
      <span class="px-2 py-0.5 rounded-full ${dev === "cuda" ? "bg-indigo-950 text-indigo-300" : "bg-slate-800 text-slate-300"}">
        ASR: ${dev.toUpperCase()}
      </span>
      <span class="px-2 py-0.5 rounded-full bg-slate-800 text-slate-300">
        LLM: ${escapeHtml(state.settings.active_provider)}
      </span>
    `;

    // Populate genre presets & voices
    $("cfgGenrePreset").innerHTML = state.presets
      .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`)
      .join("");

    const voiceOptions = state.voices
      .map((v) => `<option value="${escapeHtml(v.id)}">${escapeHtml(v.name)}</option>`)
      .join("");
    $("cfgTtsVoice").innerHTML = voiceOptions;

    $("dubTtsEngine").innerHTML = state.ttsEngines
      .map((e) => `<option value="${escapeHtml(e.id)}">${escapeHtml(e.name)}</option>`)
      .join("");
    populateVoicesForEngine(state.settings.tts_engine || "edge_tts", state.settings.tts_voice || "th-TH-NiwatNeural");

    $("cfgAsrModel").value = state.settings.asr_model || "large-v3-turbo";
    $("cfgAsrDevice").value = state.settings.asr_device || "auto";
    $("cfgBatchSize").value = state.settings.batch_size || 25;
    $("cfgTtsVoice").value = state.settings.tts_voice || "th-TH-NiwatNeural";
    const bgmPct = Math.round((state.settings.bgm_volume ?? 0.85) * 100);
    $("cfgBgmVol").value = bgmPct;
    $("lblBgmVol").textContent = `${bgmPct}%`;
    $("cfgSeparateVocals").checked = state.settings.separate_vocals !== false;
  } catch (err) {
    toast(`โหลดค่าตั้งค่าไม่สำเร็จ: ${err.message}`, "error");
  }
}

function openSettingsModal() {
  if (!state.settings) return;
  $("setActiveProvider").value = state.settings.active_provider;
  syncProviderFieldsInModal(state.settings.active_provider);
  $("setBatchSize").value = state.settings.batch_size;
  $("setContextWindow").value = state.settings.context_window;
  $("setMaxRetries").value = state.settings.max_retries;
  $("setGeminiTtsModel").value = state.settings.gemini_tts_model || "gemini-2.5-flash-preview-tts";
  $("setF5TtsUrl").value = state.settings.f5_tts_api_url || "http://127.0.0.1:7860";
  $("setElevenLabsKey").value = state.settings.elevenlabs_api_key || "";
  $("setBotnoiToken").value = state.settings.botnoi_api_token || "";
  $("testLlmStatus").textContent = "";
  $("settingsModal").classList.remove("hidden");
}

function populateVoicesForEngine(engineId, selectedVoiceId = "") {
  const eng = state.ttsEngines.find((e) => e.id === engineId) || state.ttsEngines[0];
  const voices = eng?.voices || state.voices || [];
  $("dubVoice").innerHTML = voices
    .map((v) => `<option value="${escapeHtml(v.id)}">${escapeHtml(v.name)}</option>`)
    .join("");
  if (selectedVoiceId && voices.some((v) => v.id === selectedVoiceId)) {
    $("dubVoice").value = selectedVoiceId;
  }
}

function syncProviderFieldsInModal(providerName) {
  const prov = state.settings?.providers?.[providerName] || {};
  $("setActiveModel").value =
    providerName === state.settings.active_provider
      ? state.settings.active_model || prov.default_model || ""
      : prov.default_model || "";
  $("setProviderKey").value = prov.api_key || "";
  $("setProviderBaseUrl").value = prov.base_url || "";
}

async function saveSettingsFromModal() {
  const prov = $("setActiveProvider").value;
  const model = $("setActiveModel").value.trim();
  const patch = {
    active_provider: prov,
    active_model: model,
    batch_size: parseInt($("setBatchSize").value, 10) || 25,
    context_window: parseInt($("setContextWindow").value, 10) || 5,
    max_retries: parseInt($("setMaxRetries").value, 10) || 3,
    gemini_tts_model: $("setGeminiTtsModel").value.trim() || "gemini-2.5-flash-preview-tts",
    f5_tts_api_url: $("setF5TtsUrl").value.trim() || "http://127.0.0.1:7860",
    elevenlabs_api_key: $("setElevenLabsKey").value.trim(),
    botnoi_api_token: $("setBotnoiToken").value.trim(),
    providers: {
      [prov]: {
        api_key: $("setProviderKey").value.trim(),
        base_url: $("setProviderBaseUrl").value.trim(),
        default_model: model,
      },
    },
  };
  try {
    await apiFetch("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    await loadSettings();
    $("settingsModal").classList.add("hidden");
    toast("บันทึกการตั้งค่าเรียบร้อย", "success");
  } catch (err) {
    toast(`บันทึกไม่สำเร็จ: ${err.message}`, "error");
  }
}

async function testLLMFromModal() {
  const statusEl = $("testLlmStatus");
  statusEl.textContent = "กำลังทดสอบ...";
  statusEl.className = "text-xs text-amber-400";
  try {
    const res = await apiFetch("/api/settings/test-llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: $("setActiveProvider").value,
        model: $("setActiveModel").value.trim(),
        api_key: $("setProviderKey").value.trim(),
        base_url: $("setProviderBaseUrl").value.trim(),
      }),
    });
    statusEl.textContent = `เชื่อมต่อสำเร็จ! (${res.latency_ms} ms)`;
    statusEl.className = "text-xs text-emerald-400";
  } catch (err) {
    statusEl.textContent = `เชื่อมต่อไม่สำเร็จ: ${err.message}`;
    statusEl.className = "text-xs text-rose-400";
  }
}

// ------------------------------------------------------------------
// Job List & View Switching
// ------------------------------------------------------------------

async function refreshJobList() {
  try {
    const data = await apiFetch("/api/jobs");
    state.jobs = data.jobs || [];
    renderJobList();
  } catch (err) {
    console.error(err);
  }
}

function renderJobList() {
  const box = $("jobList");
  if (!state.jobs.length) {
    box.innerHTML = `<p class="text-xs text-slate-500 text-center py-6">ยังไม่มีโปรเจกต์ กดปุ่มด้านบนเพื่อเริ่ม</p>`;
    return;
  }
  box.innerHTML = state.jobs
    .map((j) => {
      const [label, cls] = STATUS_LABELS[j.status] || [j.status, "bg-slate-800 text-slate-300"];
      const active = j.id === state.currentJobId ? "bg-slate-800 border-indigo-500/70" : "bg-slate-900/40 border-transparent hover:bg-slate-800/60";
      return `
        <button data-job-id="${escapeHtml(j.id)}"
          class="job-item w-full text-left p-2.5 rounded-lg border transition ${active}">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold text-slate-100 truncate">${escapeHtml(j.title)}</span>
            <span class="text-[10px] px-1.5 py-0.5 rounded-full shrink-0 ${cls}">${escapeHtml(label)}</span>
          </div>
          <div class="mt-1.5 w-full h-1 bg-slate-950 rounded-full overflow-hidden">
            <div class="h-full bg-indigo-500" style="width: ${Math.round(j.progress || 0)}%"></div>
          </div>
        </button>
      `;
    })
    .join("");

  box.querySelectorAll(".job-item").forEach((btn) => {
    btn.addEventListener("click", () => openJobStudio(btn.dataset.jobId));
  });
}

function showNewProjectView() {
  disconnectSSE();
  state.currentJobId = null;
  state.currentJob = null;
  $("viewJobStudio").classList.add("hidden");
  $("viewNewProject").classList.remove("hidden");
  renderJobList();
}

// ------------------------------------------------------------------
// New Project: URL Inspect & Creation
// ------------------------------------------------------------------

async function inspectUrlHandler() {
  const url = $("inputUrl").value.trim();
  if (!url) return toast("กรุณาวางลิงก์ YouTube หรือ Bilibili ก่อน", "error");

  const btn = $("btnInspectUrl");
  btn.disabled = true;
  btn.textContent = "กำลังตรวจสอบ...";
  try {
    const fd = new FormData();
    fd.append("url", url);
    const cookieFile = $("inputCookies").files[0];
    if (cookieFile) fd.append("cookies", cookieFile);

    const info = await apiFetch("/api/jobs/inspect-url", { method: "POST", body: fd });
    state.inspectedEntriesCount = info.entry_count || 1;
    $("inspectResultBox").classList.remove("hidden");
    $("inspectTitle").textContent = info.title;
    $("inspectMeta").textContent = `แหล่งที่มา: ${info.extractor || "web"} | จำนวนตอน: ${info.entry_count}`;
    if (!$("inputUrlTitle").value.trim()) $("inputUrlTitle").value = info.title;

    const subBadge = $("inspectSubBadge");
    if (info.has_zh_subtitles) {
      subBadge.textContent = `พบ Softsub จีน (${info.available_zh_subs.join(", ")})`;
      subBadge.className = "text-xs px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300";
    } else {
      subBadge.textContent = "ไม่มี Softsub (จะใช้ faster-whisper)";
      subBadge.className = "text-xs px-2 py-0.5 rounded-full bg-amber-950 text-amber-300";
    }

    if (info.is_playlist && info.entries?.length > 1) {
      $("playlistSelectorBox").classList.remove("hidden");
      $("inputPlaylistItems").value = `1-${Math.min(3, info.entries.length)}`;
      $("playlistEntriesList").innerHTML = info.entries
        .map((e) => `<div><span class="text-indigo-400 font-mono">#${e.index}</span> ${escapeHtml(e.title)}</div>`)
        .join("");
    } else {
      $("playlistSelectorBox").classList.add("hidden");
      $("inputPlaylistItems").value = "";
    }
    toast("ตรวจสอบลิงก์สำเร็จ", "success");
  } catch (err) {
    toast(`ตรวจสอบลิงก์ไม่สำเร็จ: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "🔍 ตรวจสอบลิงก์";
  }
}

async function createProjectHandler() {
  const btn = $("btnCreateJob");
  btn.disabled = true;
  const origText = btn.textContent;
  btn.textContent = "กำลังสร้างโปรเจกต์...";

  try {
    const fd = new FormData();
    fd.append("genre_preset", $("cfgGenrePreset").value);
    fd.append("asr_model", $("cfgAsrModel").value);
    fd.append("asr_device", $("cfgAsrDevice").value);
    fd.append("batch_size", $("cfgBatchSize").value);
    fd.append("tts_voice", $("cfgTtsVoice").value);
    fd.append("original_volume", String(Number($("cfgOrigVol").value) / 100));
    fd.append("separate_vocals", $("cfgSeparateVocals").checked ? "true" : "false");
    fd.append("bgm_volume", String(Number($("cfgBgmVol").value) / 100));
    fd.append("export_format", $("cfgExportFormat").value);
    fd.append("burn_subtitles", $("cfgBurnSub").checked ? "true" : "false");
    fd.append("auto_start", "true");

    let firstJobId = null;
    if (state.sourceMode === "url") {
      const url = $("inputUrl").value.trim();
      if (!url) throw new Error("กรุณาวางลิงก์วิดีโอก่อน");
      fd.append("url", url);
      fd.append("title", $("inputUrlTitle").value.trim());
      fd.append("playlist_items", $("inputPlaylistItems").value.trim());
      fd.append("total_entries", String(state.inspectedEntriesCount || 1));
      const cookieFile = $("inputCookies").files[0];
      if (cookieFile) fd.append("cookies", cookieFile);

      const res = await apiFetch("/api/jobs/from-url", { method: "POST", body: fd });
      firstJobId = res.jobs?.[0]?.job_id;
      toast(`สร้าง ${res.jobs.length} โปรเจกต์เรียบร้อย เริ่มทำงานแล้ว`, "success");
    } else {
      const f = $("inputUploadFile").files[0];
      if (!f) throw new Error("กรุณาเลือกไฟล์ที่ต้องการอัปโหลด");
      fd.append("file", f);
      fd.append("title", $("inputUploadTitle").value.trim());

      const res = await apiFetch("/api/jobs/upload", { method: "POST", body: fd });
      firstJobId = res.job?.job_id;
      toast("อัปโหลดไฟล์และเริ่มเตรียมข้อมูลแล้ว", "success");
    }

    await refreshJobList();
    if (firstJobId) await openJobStudio(firstJobId);
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

// ------------------------------------------------------------------
// Job Studio & Real-time SSE
// ------------------------------------------------------------------

async function openJobStudio(jobId) {
  disconnectSSE();
  state.currentJobId = jobId;
  state.subPage = 1;
  $("viewNewProject").classList.add("hidden");
  $("viewJobStudio").classList.remove("hidden");

  await reloadCurrentJob();
  connectSSE(jobId);
  renderJobList();

  // Auto-select most relevant tab based on status
  const st = state.currentJob?.status;
  if (st === "AWAITING_GLOSSARY" || st === "GLOSSARY_EXTRACTING") {
    switchStudioTab("glossary");
  } else if (st === "AWAITING_REVIEW" || st === "TRANSLATING") {
    switchStudioTab("subtitles");
  } else if (st === "DUBBING" || st === "MIXING" || st === "COMPLETED") {
    switchStudioTab("dubbing");
  } else {
    switchStudioTab("glossary");
  }
}

async function reloadCurrentJob() {
  if (!state.currentJobId) return;
  const data = await apiFetch(`/api/jobs/${state.currentJobId}`);
  state.currentJob = data.job;
  state.currentGlossary = data.glossary;
  state.isRunning = Boolean(data.is_running);

  renderJobHeader();
  renderGlossaryEditor();
  renderSubtitleTable();
  renderDubbingTab();
}

function connectSSE(jobId) {
  disconnectSSE();
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  state.sse = es;

  es.addEventListener("progress", async (ev) => {
    try {
      const payload = JSON.parse(ev.data);
      updateLiveProgressUI(payload);
      if (payload.log) appendLogLine(payload.log);

      // Reload full job data on stage milestones
      if (["AWAITING_GLOSSARY", "AWAITING_REVIEW", "COMPLETED", "PAUSED", "FAILED"].includes(payload.status)) {
        await reloadCurrentJob();
        await refreshJobList();
      }
    } catch (_) {}
  });

  es.addEventListener("log", (ev) => {
    try {
      appendLogLine(JSON.parse(ev.data));
    } catch (_) {}
  });
}

function disconnectSSE() {
  if (state.sse) {
    state.sse.close();
    state.sse = null;
  }
}

function updateLiveProgressUI(p) {
  const [label, cls] = STATUS_LABELS[p.status] || [p.status, "bg-slate-800 text-slate-300"];
  $("jobStatusBadge").textContent = label;
  $("jobStatusBadge").className = `text-xs px-2.5 py-0.5 rounded-full font-medium ${cls}`;
  const pct = Math.round(p.progress || 0);
  $("jobProgressPct").textContent = `${pct}%`;
  $("jobProgressBar").style.width = `${pct}%`;
  if (p.log?.msg) $("jobProgressLabel").textContent = p.log.msg;

  const activeStatuses = ["INGESTING", "SEPARATING", "ASR_RUNNING", "GLOSSARY_EXTRACTING", "TRANSLATING", "DUBBING", "MIXING"];
  const running = activeStatuses.includes(p.status);
  $("btnPauseJob").classList.toggle("hidden", !running);
  $("btnResumeJob").classList.toggle("hidden", running || p.status === "COMPLETED");

  if (p.error_message) {
    $("jobErrorBox").textContent = `ข้อผิดพลาด: ${p.error_message}`;
    $("jobErrorBox").classList.remove("hidden");
  } else {
    $("jobErrorBox").classList.add("hidden");
  }
}

function appendLogLine(entry) {
  const drawer = $("logsDrawer");
  const color = entry.level === "ERROR" ? "text-rose-400" : entry.level === "WARNING" ? "text-amber-300" : "text-slate-300";
  const div = document.createElement("div");
  div.className = color;
  div.textContent = `[${(entry.ts || "").slice(11, 19)}] [${entry.stage}] ${entry.msg}`;
  drawer.appendChild(div);
  drawer.scrollTop = drawer.scrollHeight;
}

function renderJobHeader() {
  const job = state.currentJob;
  if (!job) return;
  $("jobTitle").textContent = job.title;
  const totalSegs = job.segments?.length || 0;
  const translatedSegs = (job.segments || []).filter((s) => s.th && s.th.trim()).length;
  $("jobMetaLine").textContent = `ID: ${job.job_id} | ซับทั้งหมด: ${totalSegs} บรรทัด (แปลแล้ว ${translatedSegs}) | แนวเรื่อง: ${job.config.translation.genre_preset} | โมเดล: ${job.config.translation.provider}/${job.config.translation.model}`;

  updateLiveProgressUI({
    status: job.status,
    progress: job.progress,
    error_message: job.error_message,
    log: job.logs?.[job.logs.length - 1],
  });

  // Render 5-step pipeline stepper
  const cp = job.checkpoint;
  const steps = [
    { name: "1. นำเข้าสื่อ", done: cp.ingest_done },
    { name: "2. ถอดเสียง ASR", done: cp.asr_done },
    { name: "3. คลังศัพท์", done: cp.glossary_done },
    { name: "4. แปลซับไทย", done: totalSegs > 0 && translatedSegs === totalSegs },
    { name: "5. พากย์ & Export", done: job.status === "COMPLETED" },
  ];
  $("pipelineStepper").innerHTML = steps
    .map(
      (s) => `
      <div class="py-1.5 px-2 rounded-lg border ${s.done ? "bg-emerald-950/60 border-emerald-800 text-emerald-300" : "bg-slate-950 border-slate-800 text-slate-400"}">
        ${s.done ? "✓ " : ""}${s.name}
      </div>`
    )
    .join("");

  // Populate logs
  const drawer = $("logsDrawer");
  drawer.innerHTML = "";
  (job.logs || []).slice(-100).forEach(appendLogLine);

  // Export links
  $("btnExportSrtTh").href = `/api/jobs/${job.job_id}/export/srt_th`;
  $("btnExportSrtBi").href = `/api/jobs/${job.job_id}/export/srt_bilingual`;
}

function switchStudioTab(tab) {
  const tabs = {
    glossary: ["studioTabGlossary", "panelGlossary"],
    subtitles: ["studioTabSubtitles", "panelSubtitles"],
    dubbing: ["studioTabDubbing", "panelDubbing"],
  };
  Object.entries(tabs).forEach(([k, [btnId, panelId]]) => {
    $(btnId).classList.toggle("active", k === tab);
    $(btnId).classList.toggle("text-slate-300", k !== tab);
    $(panelId).classList.toggle("hidden", k !== tab);
  });
}

// ------------------------------------------------------------------
// TAB 1: Glossary Editor
// ------------------------------------------------------------------

function renderGlossaryEditor() {
  const g = state.currentGlossary;
  if (!g) return;

  $("glossaryCharBody").innerHTML = (g.characters || [])
    .map((c, idx) => renderCharRow(c, idx))
    .join("");

  $("glossaryTermBody").innerHTML = (g.terms || [])
    .map((t, idx) => renderTermRow(t, idx))
    .join("");

  $("glossaryStyleNotes").value = g.style_notes || "";
}

function renderCharRow(c = {}, idx = 0) {
  return `
    <tr class="char-row">
      <td class="py-1.5 pr-2"><input data-f="zh" value="${escapeHtml(c.zh)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800" /></td>
      <td class="py-1.5 pr-2"><input data-f="th" value="${escapeHtml(c.th)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800 text-indigo-300" /></td>
      <td class="py-1.5 pr-2">
        <select data-f="gender" class="w-full px-1.5 py-1 rounded bg-slate-950 border border-slate-800">
          <option value="male" ${c.gender === "male" ? "selected" : ""}>ชาย</option>
          <option value="female" ${c.gender === "female" ? "selected" : ""}>หญิง</option>
          <option value="unknown" ${!["male", "female"].includes(c.gender) ? "selected" : ""}>ไม่ระบุ</option>
        </select>
      </td>
      <td class="py-1.5 pr-2"><input data-f="role" value="${escapeHtml(c.role)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800" /></td>
      <td class="py-1.5 pr-2"><input data-f="pronouns" value="${escapeHtml(c.pronouns)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800" /></td>
      <td class="py-1.5 pr-2"><input data-f="notes" value="${escapeHtml(c.notes)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800" /></td>
      <td class="py-1.5 text-right"><button onclick="this.closest('tr').remove()" class="text-rose-400 hover:text-rose-300 px-1">✕</button></td>
    </tr>
  `;
}

function renderTermRow(t = {}, idx = 0) {
  const cats = ["realm", "skill", "location", "monster", "system", "term"];
  return `
    <tr class="term-row">
      <td class="py-1.5 pr-2"><input data-f="zh" value="${escapeHtml(t.zh)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800" /></td>
      <td class="py-1.5 pr-2"><input data-f="th" value="${escapeHtml(t.th)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800 text-emerald-300" /></td>
      <td class="py-1.5 pr-2">
        <select data-f="category" class="w-full px-1.5 py-1 rounded bg-slate-950 border border-slate-800">
          ${cats.map((c) => `<option value="${c}" ${t.category === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
      </td>
      <td class="py-1.5 pr-2"><input data-f="notes" value="${escapeHtml(t.notes)}" class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800" /></td>
      <td class="py-1.5 text-right"><button onclick="this.closest('tr').remove()" class="text-rose-400 hover:text-rose-300 px-1">✕</button></td>
    </tr>
  `;
}

function collectGlossaryFromDOM() {
  const characters = [];
  document.querySelectorAll("#glossaryCharBody .char-row").forEach((tr) => {
    const get = (f) => tr.querySelector(`[data-f="${f}"]`)?.value?.trim() || "";
    if (get("zh") || get("th")) {
      characters.push({
        zh: get("zh"),
        th: get("th"),
        gender: get("gender") || "unknown",
        role: get("role"),
        pronouns: get("pronouns"),
        notes: get("notes"),
      });
    }
  });
  const terms = [];
  document.querySelectorAll("#glossaryTermBody .term-row").forEach((tr) => {
    const get = (f) => tr.querySelector(`[data-f="${f}"]`)?.value?.trim() || "";
    if (get("zh") || get("th")) {
      terms.push({
        zh: get("zh"),
        th: get("th"),
        category: get("category") || "term",
        notes: get("notes"),
      });
    }
  });
  return {
    glossary_id: state.currentGlossary?.glossary_id || `g_${state.currentJobId}`,
    genre_preset: state.currentJob?.config?.translation?.genre_preset || "survival_horror",
    characters,
    terms,
    style_notes: $("glossaryStyleNotes").value.trim(),
  };
}

async function saveGlossaryHandler(startTranslateAfter = false) {
  if (!state.currentJobId) return;
  try {
    const payload = collectGlossaryFromDOM();
    await apiFetch(`/api/jobs/${state.currentJobId}/glossary`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.currentGlossary = payload;
    toast("บันทึกคลังศัพท์เรียบร้อย", "success");

    if (startTranslateAfter) {
      await apiFetch(`/api/jobs/${state.currentJobId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stage: "translate" }),
      });
      toast("เริ่มแปลซับไตเติลแล้ว!", "success");
      switchStudioTab("subtitles");
    }
  } catch (err) {
    toast(`บันทึกคลังศัพท์ไม่สำเร็จ: ${err.message}`, "error");
  }
}

// ------------------------------------------------------------------
// TAB 2: Subtitle Review Editor
// ------------------------------------------------------------------

function getFilteredSegments() {
  const segs = state.currentJob?.segments || [];
  const q = $("subSearch").value.trim().toLowerCase();
  const filter = $("subFilter").value;
  return segs.filter((s) => {
    if (filter === "needs_fix" && s.th && !s.th.includes("[รอแก้]")) return false;
    if (filter === "edited" && !s.th_edited) return false;
    if (q) {
      const hay = `${s.id} ${s.zh} ${s.th}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderSubtitleTable() {
  const filtered = getFilteredSegments();
  const totalPages = Math.max(1, Math.ceil(filtered.length / state.subPageSize));
  if (state.subPage > totalPages) state.subPage = totalPages;

  const start = (state.subPage - 1) * state.subPageSize;
  const pageItems = filtered.slice(start, start + state.subPageSize);

  $("subCountLabel").textContent = `แสดง ${filtered.length} บรรทัด`;
  $("subPageInfo").textContent = `หน้า ${state.subPage} / ${totalPages}`;
  $("btnSubPrevPage").disabled = state.subPage <= 1;
  $("btnSubNextPage").disabled = state.subPage >= totalPages;

  const tbody = $("subtitleTableBody");
  if (!pageItems.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="py-8 text-center text-slate-500">ยังไม่มีข้อมูลซับไตเติล</td></tr>`;
    return;
  }

  const emoOpts = state.emotions.length
    ? state.emotions
    : [
        { id: "normal", label: "ปกติ" },
        { id: "angry", label: "โกรธ" },
        { id: "scared", label: "ตกใจ" },
        { id: "whisper", label: "กระซิบ" },
        { id: "excited", label: "ตื่นเต้น" },
        { id: "sad", label: "เศร้า" },
        { id: "sarcastic", label: "กวนๆ" },
      ];

  tbody.innerHTML = pageItems
    .map((s) => {
      const warn = s.th && s.th.includes("[รอแก้]") ? "border-amber-600/80" : "border-slate-800";
      const tempoBadge = s.dub?.applied_atempo > 1.01
        ? `<span class="text-[10px] text-amber-400 block mt-0.5">⚡ ${s.dub.applied_atempo}x</span>`
        : "";
      return `
        <tr data-seg-id="${s.id}" class="hover:bg-slate-950/50">
          <td class="py-2 px-3 align-top font-mono text-[11px] text-slate-400">
            <div class="text-indigo-400 font-semibold">#${s.id}</div>
            <div>${formatMs(s.start_ms)}</div>
            <div class="text-slate-600">→ ${formatMs(s.end_ms)}</div>
            ${tempoBadge}
          </td>
          <td class="py-2 px-3 align-top space-y-1.5">
            <input data-seg-speaker="${s.id}" value="${escapeHtml(s.speaker || "ผู้บรรยาย")}"
              placeholder="ผู้พูด"
              class="w-full px-2 py-1 rounded bg-slate-950 border border-slate-800 text-[11px] text-indigo-300" />
            <select data-seg-emotion="${s.id}"
              class="w-full px-1.5 py-1 rounded bg-slate-950 border border-slate-800 text-[11px] text-slate-300">
              ${emoOpts.map((e) => `<option value="${e.id}" ${(s.emotion || "normal") === e.id ? "selected" : ""}>${escapeHtml(e.label)}</option>`).join("")}
            </select>
          </td>
          <td class="py-2 px-3 align-top text-slate-300 leading-relaxed">${escapeHtml(s.zh)}</td>
          <td class="py-2 px-3 align-top">
            <textarea data-seg-input="${s.id}" rows="2"
              class="sub-textarea w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border ${warn} text-sm text-white focus:outline-none focus:border-indigo-500">${escapeHtml(s.th)}</textarea>
          </td>
          <td class="py-2 px-3 align-top text-right space-y-1.5">
            <button data-refine-id="${s.id}" class="btn-refine w-full px-2 py-1 rounded bg-indigo-950 hover:bg-indigo-900 text-indigo-300 border border-indigo-800/60 text-[11px]">
              ✨ AI เกลาใหม่
            </button>
            <button data-preview-id="${s.id}" class="btn-preview-tts w-full px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px]">
              🔊 ฟังเสียง
            </button>
          </td>
        </tr>
      `;
    })
    .join("");

  // Helper to persist any inline change (th, speaker, emotion)
  const saveRow = async (segId) => {
    const ta = tbody.querySelector(`textarea[data-seg-input="${segId}"]`);
    const spIn = tbody.querySelector(`input[data-seg-speaker="${segId}"]`);
    const emoSel = tbody.querySelector(`select[data-seg-emotion="${segId}"]`);
    const payload = {
      th: ta ? ta.value.trim() : "",
      speaker: spIn ? spIn.value.trim() : "ผู้บรรยาย",
      emotion: emoSel ? emoSel.value : "normal",
    };
    try {
      await apiFetch(`/api/jobs/${state.currentJobId}/segments/${segId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const seg = state.currentJob.segments.find((x) => x.id === segId);
      if (seg) {
        seg.th = payload.th;
        seg.speaker = payload.speaker;
        seg.emotion = payload.emotion;
        seg.th_edited = true;
      }
      toast(`บันทึกบรรทัด #${segId} แล้ว`, "success");
    } catch (err) {
      toast(`บันทึกไม่สำเร็จ: ${err.message}`, "error");
    }
  };

  tbody.querySelectorAll("textarea[data-seg-input]").forEach((el) => {
    el.addEventListener("change", () => saveRow(Number(el.dataset.segInput)));
  });
  tbody.querySelectorAll("input[data-seg-speaker]").forEach((el) => {
    el.addEventListener("change", () => saveRow(Number(el.dataset.segSpeaker)));
  });
  tbody.querySelectorAll("select[data-seg-emotion]").forEach((el) => {
    el.addEventListener("change", () => saveRow(Number(el.dataset.segEmotion)));
  });

  // Bind AI Refine
  tbody.querySelectorAll(".btn-refine").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const segId = Number(btn.dataset.refineId);
      const instruction = window.prompt(
        `คำสั่งเพิ่มเติมสำหรับ AI เกลาบรรทัด #${segId} (เว้นว่างเพื่อเกลาให้เป็นธรรมชาติอัตโนมัติ):`,
        ""
      );
      if (instruction === null) return; // cancelled
      btn.disabled = true;
      btn.textContent = "กำลังเกลา...";
      try {
        const res = await apiFetch(`/api/jobs/${state.currentJobId}/segments/${segId}/refine`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ instruction }),
        });
        const updated = res.segment;
        const seg = state.currentJob.segments.find((x) => x.id === segId);
        if (seg) {
          seg.th = updated.th;
          seg.th_edited = true;
        }
        const ta = tbody.querySelector(`textarea[data-seg-input="${segId}"]`);
        if (ta) ta.value = updated.th;
        toast(`AI เกลาบรรทัด #${segId} เรียบร้อย`, "success");
      } catch (err) {
        toast(`เกลาไม่สำเร็จ: ${err.message}`, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "✨ AI เกลาใหม่";
      }
    });
  });

  // Bind TTS Preview
  tbody.querySelectorAll(".btn-preview-tts").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const segId = Number(btn.dataset.previewId);
      const ta = tbody.querySelector(`textarea[data-seg-input="${segId}"]`);
      const text = ta ? ta.value.trim() : "";
      if (!text) return toast("ยังไม่มีข้อความภาษาไทยในบรรทัดนี้", "error");

      btn.disabled = true;
      btn.textContent = "กำลังเจน...";
      try {
        const res = await fetch(`/api/jobs/${state.currentJobId}/segments/${segId}/preview-tts`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            voice: $("dubVoice").value,
            base_rate: $("dubBaseRate").value,
          }),
        });
        if (!res.ok) throw new Error("สร้างเสียงตัวอย่างไม่สำเร็จ");
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const audio = $("previewAudioPlayer");
        audio.src = url;
        audio.play();
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "🔊 ฟังเสียง";
      }
    });
  });
}

// ------------------------------------------------------------------
// TAB 3: Dubbing & Export
// ------------------------------------------------------------------

function renderDubbingTab() {
  const job = state.currentJob;
  if (!job) return;
  const d = job.config.dubbing;
  $("dubTtsEngine").value = d.tts_engine || "edge_tts";
  populateVoicesForEngine(d.tts_engine || "edge_tts", d.voice || "th-TH-NiwatNeural");
  $("dubBaseRate").value = d.base_rate || "+0%";
  $("dubMaxAtempo").value = d.max_atempo ?? 1.35;
  const volPct = Math.round((d.original_volume ?? 0.18) * 100);
  $("dubOrigVol").value = volPct;
  $("lblDubOrigVol").textContent = `${volPct}%`;
  const bgmPct = Math.round((d.bgm_volume ?? 0.85) * 100);
  $("dubBgmVol").value = bgmPct;
  $("lblDubBgmVol").textContent = `${bgmPct}%`;
  $("dubMultiSpeaker").checked = d.enable_multi_speaker !== false;
  $("dubSeparateVocals").checked = d.separate_vocals !== false;
  $("dubExportFormat").value = d.export_format || "both";
  $("dubBurnSub").checked = Boolean(d.burn_subtitles);

  const hasBgm = Boolean(job.input?.bgm_sfx_path);
  $("dubSeparationStatus").innerHTML = hasBgm
    ? `<span class="text-emerald-400">✓ แยกแทร็ก BGM/SFX เรียบร้อยแล้ว</span>`
    : `<span class="text-amber-300">ยังไม่ได้แยกแทร็ก BGM/SFX</span>`;

  renderVoiceCastTable(d.voice_cast || []);

  const out = job.outputs || {};
  const cards = [];
  if (out.srt_th) {
    cards.push(`<a href="/api/jobs/${job.job_id}/export/srt_th" target="_blank" class="p-3 rounded-lg bg-slate-950 border border-slate-800 hover:border-indigo-500 text-xs flex items-center justify-between"><span>📄 ซับไทย (.srt)</span><span class="text-indigo-400">ดาวน์โหลด</span></a>`);
  }
  if (out.srt_bilingual) {
    cards.push(`<a href="/api/jobs/${job.job_id}/export/srt_bilingual" target="_blank" class="p-3 rounded-lg bg-slate-950 border border-slate-800 hover:border-indigo-500 text-xs flex items-center justify-between"><span>📄 ซับสองภาษา (.srt)</span><span class="text-indigo-400">ดาวน์โหลด</span></a>`);
  }
  if (out.audio_mp3) {
    cards.push(`<a href="/api/jobs/${job.job_id}/export/mp3" target="_blank" class="p-3 rounded-lg bg-slate-950 border border-emerald-800/70 hover:border-emerald-500 text-xs flex items-center justify-between"><span>🎵 เสียงพากย์มิกซ์ (.mp3)</span><span class="text-emerald-400">ดาวน์โหลด</span></a>`);
  }
  if (out.video_mp4) {
    cards.push(`<a href="/api/jobs/${job.job_id}/export/mp4" target="_blank" class="p-3 rounded-lg bg-slate-950 border border-emerald-800/70 hover:border-emerald-500 text-xs flex items-center justify-between"><span>🎬 วิดีโอพากย์ไทย (.mp4)</span><span class="text-emerald-400">ดาวน์โหลด</span></a>`);
  }
  $("outputLinks").innerHTML = cards.length
    ? cards.join("")
    : `<p class="text-xs text-slate-500 col-span-full">ยังไม่มีไฟล์ Export กดปุ่ม "เริ่มสร้างเสียงพากย์ &amp; Export" ด้านบน</p>`;

  const previewBox = $("outputMediaPreview");
  if (out.video_mp4) {
    previewBox.innerHTML = `<video controls class="w-full max-h-96 rounded-lg bg-black border border-slate-800" src="/api/jobs/${job.job_id}/export/mp4?t=${Date.now()}"></video>`;
  } else if (out.audio_mp3) {
    previewBox.innerHTML = `<audio controls class="w-full" src="/api/jobs/${job.job_id}/export/mp3?t=${Date.now()}"></audio>`;
  } else {
    previewBox.innerHTML = "";
  }
}

function renderVoiceCastRow(entry = {}) {
  const engId = entry.engine || $("dubTtsEngine").value || "edge_tts";
  const eng = state.ttsEngines.find((e) => e.id === engId) || state.ttsEngines[0];
  const voices = eng?.voices || state.voices || [];
  const voiceOpts = voices
    .map((v) => `<option value="${escapeHtml(v.id)}" ${v.id === entry.voice_id ? "selected" : ""}>${escapeHtml(v.name)}</option>`)
    .join("");
  const engOpts = state.ttsEngines
    .map((e) => `<option value="${escapeHtml(e.id)}" ${e.id === engId ? "selected" : ""}>${escapeHtml(e.id)}</option>`)
    .join("");
  const refBadge = entry.ref_audio_path
    ? `<span class="text-[10px] text-emerald-400 truncate max-w-[110px]" title="${escapeHtml(entry.ref_audio_path)}">✓ มีไฟล์แล้ว</span>`
    : `<span class="text-[10px] text-slate-500">ยังไม่มี</span>`;

  return `
    <tr class="cast-row">
      <td class="py-1.5 pr-2"><input data-cf="speaker" value="${escapeHtml(entry.speaker || "")}" placeholder="ชื่อตัวละคร" class="w-full px-2 py-1 rounded bg-slate-900 border border-slate-800 text-indigo-300" /></td>
      <td class="py-1.5 pr-2"><select data-cf="engine" class="cast-engine-sel w-full px-1.5 py-1 rounded bg-slate-900 border border-slate-800">${engOpts}</select></td>
      <td class="py-1.5 pr-2"><select data-cf="voice_id" class="cast-voice-sel w-full px-1.5 py-1 rounded bg-slate-900 border border-slate-800">${voiceOpts}</select></td>
      <td class="py-1.5 pr-2"><input data-cf="pitch" value="${escapeHtml(entry.pitch || "+0Hz")}" placeholder="+0Hz" class="w-full px-2 py-1 rounded bg-slate-900 border border-slate-800 font-mono" /></td>
      <td class="py-1.5 pr-2"><input data-cf="rate" value="${escapeHtml(entry.rate || "+0%")}" placeholder="+0%" class="w-full px-2 py-1 rounded bg-slate-900 border border-slate-800 font-mono" /></td>
      <td class="py-1.5 pr-2">
        <div class="flex items-center gap-1.5">
          <input type="hidden" data-cf="ref_audio_path" value="${escapeHtml(entry.ref_audio_path || "")}" />
          ${refBadge}
          <label class="cursor-pointer px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-200">
            อัปโหลด
            <input type="file" accept=".wav,.mp3,.m4a" class="cast-ref-upload hidden" />
          </label>
        </div>
      </td>
      <td class="py-1.5 text-right"><button onclick="this.closest('tr').remove()" class="text-rose-400 hover:text-rose-300 px-1">✕</button></td>
    </tr>
  `;
}

function renderVoiceCastTable(castList) {
  const tbody = $("voiceCastBody");
  if (!castList.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="py-4 text-center text-slate-500">ยังไม่มีรายการตัวละคร กด "✨ จัดเสียงอัตโนมัติตาม Engine" หรือ "+ เพิ่มตัวละคร"</td></tr>`;
    return;
  }
  tbody.innerHTML = castList.map(renderVoiceCastRow).join("");
  bindVoiceCastRowEvents();
}

function bindVoiceCastRowEvents() {
  document.querySelectorAll("#voiceCastBody .cast-engine-sel").forEach((sel) => {
    sel.onchange = () => {
      const tr = sel.closest("tr");
      const vSel = tr.querySelector(".cast-voice-sel");
      const eng = state.ttsEngines.find((e) => e.id === sel.value) || state.ttsEngines[0];
      vSel.innerHTML = (eng?.voices || [])
        .map((v) => `<option value="${escapeHtml(v.id)}">${escapeHtml(v.name)}</option>`)
        .join("");
    };
  });
  document.querySelectorAll("#voiceCastBody .cast-ref-upload").forEach((inp) => {
    inp.onchange = async () => {
      const file = inp.files[0];
      if (!file || !state.currentJobId) return;
      const tr = inp.closest("tr");
      const speaker = tr.querySelector('[data-cf="speaker"]').value.trim() || "speaker";
      const fd = new FormData();
      fd.append("speaker", speaker);
      fd.append("file", file);
      try {
        const res = await apiFetch(`/api/jobs/${state.currentJobId}/voice-cast/upload-ref`, {
          method: "POST",
          body: fd,
        });
        tr.querySelector('[data-cf="ref_audio_path"]').value = res.ref_audio_path;
        toast(`อัปโหลดเสียงตัวอย่างสำหรับ "${speaker}" แล้ว`, "success");
        await reloadCurrentJob();
      } catch (err) {
        toast(`อัปโหลดไม่สำเร็จ: ${err.message}`, "error");
      }
    };
  });
}

function collectVoiceCastFromDOM() {
  const list = [];
  document.querySelectorAll("#voiceCastBody .cast-row").forEach((tr) => {
    const get = (f) => tr.querySelector(`[data-cf="${f}"]`)?.value?.trim() || "";
    const speaker = get("speaker");
    if (!speaker) return;
    list.push({
      speaker,
      engine: get("engine") || "edge_tts",
      voice_id: get("voice_id") || "th-TH-NiwatNeural",
      pitch: get("pitch") || "+0Hz",
      rate: get("rate") || "+0%",
      ref_audio_path: get("ref_audio_path") || null,
      ref_text: "",
    });
  });
  return list;
}

async function saveVoiceCastHandler() {
  if (!state.currentJobId) return;
  try {
    const cast = collectVoiceCastFromDOM();
    await apiFetch(`/api/jobs/${state.currentJobId}/voice-cast`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        enable_multi_speaker: $("dubMultiSpeaker").checked,
        tts_engine: $("dubTtsEngine").value,
        voice_cast: cast,
      }),
    });
    if (state.currentJob) state.currentJob.config.dubbing.voice_cast = cast;
    toast("บันทึกตาราง Voice Casting เรียบร้อย", "success");
  } catch (err) {
    toast(`บันทึกไม่สำเร็จ: ${err.message}`, "error");
  }
}

async function startDubbingHandler() {
  if (!state.currentJobId) return;
  try {
    const voiceCast = collectVoiceCastFromDOM();
    // Save updated dubbing config & voice cast first
    await apiFetch(`/api/jobs/${state.currentJobId}/config`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dubbing: {
          tts_engine: $("dubTtsEngine").value,
          voice: $("dubVoice").value,
          base_rate: $("dubBaseRate").value,
          max_atempo: parseFloat($("dubMaxAtempo").value) || 1.35,
          original_volume: Number($("dubOrigVol").value) / 100,
          separate_vocals: $("dubSeparateVocals").checked,
          bgm_volume: Number($("dubBgmVol").value) / 100,
          enable_multi_speaker: $("dubMultiSpeaker").checked,
          voice_cast: voiceCast,
          export_format: $("dubExportFormat").value,
          burn_subtitles: $("dubBurnSub").checked,
        },
      }),
    });
    await apiFetch(`/api/jobs/${state.currentJobId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stage: "dub" }),
    });
    toast("เริ่มสร้างเสียงพากย์และมิกซ์ไฟล์แล้ว!", "success");
  } catch (err) {
    toast(err.message, "error");
  }
}

// ------------------------------------------------------------------
// Event Binding
// ------------------------------------------------------------------

function bindEvents() {
  $("btnNewProject").addEventListener("click", showNewProjectView);
  $("btnRefreshJobs").addEventListener("click", refreshJobList);

  // Settings Modal
  $("btnOpenSettings").addEventListener("click", openSettingsModal);
  $("btnCloseSettings").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
  $("btnCancelSettings").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
  $("setActiveProvider").addEventListener("change", (e) => syncProviderFieldsInModal(e.target.value));
  $("btnSaveSettings").addEventListener("click", saveSettingsFromModal);
  $("btnTestLLM").addEventListener("click", testLLMFromModal);

  // Source Tabs
  $("srcTabUrl").addEventListener("click", () => {
    state.sourceMode = "url";
    $("srcTabUrl").classList.add("active");
    $("srcTabUpload").classList.remove("active");
    $("panelUrl").classList.remove("hidden");
    $("panelUpload").classList.add("hidden");
  });
  $("srcTabUpload").addEventListener("click", () => {
    state.sourceMode = "upload";
    $("srcTabUpload").classList.add("active");
    $("srcTabUrl").classList.remove("active");
    $("panelUpload").classList.remove("hidden");
    $("panelUrl").classList.add("hidden");
  });

  $("cfgBgmVol").addEventListener("input", (e) => ($("lblBgmVol").textContent = `${e.target.value}%`));
  $("dubBgmVol").addEventListener("input", (e) => ($("lblDubBgmVol").textContent = `${e.target.value}%`));
  $("dubOrigVol").addEventListener("input", (e) => ($("lblDubOrigVol").textContent = `${e.target.value}%`));

  $("btnInspectUrl").addEventListener("click", inspectUrlHandler);
  $("btnCreateJob").addEventListener("click", createProjectHandler);

  // Studio Controls
  $("btnToggleLogs").addEventListener("click", () => $("logsDrawer").classList.toggle("hidden"));
  $("btnPauseJob").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    await apiFetch(`/api/jobs/${state.currentJobId}/pause`, { method: "POST" });
    toast("ส่งคำสั่งหยุดพักแล้ว จะหยุดที่ Checkpoint ถัดไป", "info");
  });
  $("btnResumeJob").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    try {
      await apiFetch(`/api/jobs/${state.currentJobId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stage: "auto" }),
      });
      toast("กำลังทำงานต่อจาก Checkpoint ล่าสุด...", "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("btnDeleteJob").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    if (!window.confirm("ต้องการลบโปรเจกต์และไฟล์ทั้งหมดของงานนี้ใช่ไหม?")) return;
    await apiFetch(`/api/jobs/${state.currentJobId}`, { method: "DELETE" });
    toast("ลบโปรเจกต์แล้ว", "info");
    await refreshJobList();
    showNewProjectView();
  });

  // Studio Tabs
  $("studioTabGlossary").addEventListener("click", () => switchStudioTab("glossary"));
  $("studioTabSubtitles").addEventListener("click", () => switchStudioTab("subtitles"));
  $("studioTabDubbing").addEventListener("click", () => switchStudioTab("dubbing"));
  $("btnGoDubbing").addEventListener("click", () => switchStudioTab("dubbing"));

  // Glossary Buttons
  $("btnAddChar").addEventListener("click", () => {
    $("glossaryCharBody").insertAdjacentHTML("beforeend", renderCharRow());
  });
  $("btnAddTerm").addEventListener("click", () => {
    $("glossaryTermBody").insertAdjacentHTML("beforeend", renderTermRow());
  });
  $("btnSaveGlossary").addEventListener("click", () => saveGlossaryHandler(false));
  $("btnSaveAndTranslate").addEventListener("click", () => saveGlossaryHandler(true));
  $("btnReExtractGlossary").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    try {
      await apiFetch(`/api/jobs/${state.currentJobId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stage: "glossary", force_glossary: true }),
      });
      toast("กำลังสกัดคลังศัพท์ใหม่...", "info");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // Subtitle Search & Pagination
  $("subSearch").addEventListener("input", () => {
    state.subPage = 1;
    renderSubtitleTable();
  });
  $("subFilter").addEventListener("change", () => {
    state.subPage = 1;
    renderSubtitleTable();
  });
  $("btnSubPrevPage").addEventListener("click", () => {
    if (state.subPage > 1) {
      state.subPage--;
      renderSubtitleTable();
    }
  });
  $("btnSubNextPage").addEventListener("click", () => {
    state.subPage++;
    renderSubtitleTable();
  });

  // Dubbing, Voice Casting & Vocal Separation
  $("dubTtsEngine").addEventListener("change", (e) => populateVoicesForEngine(e.target.value));
  $("btnAddCastRow").addEventListener("click", () => {
    const tbody = $("voiceCastBody");
    if (tbody.querySelector("td[colspan]")) tbody.innerHTML = "";
    tbody.insertAdjacentHTML("beforeend", renderVoiceCastRow());
    bindVoiceCastRowEvents();
  });
  $("btnSaveVoiceCast").addEventListener("click", saveVoiceCastHandler);
  $("btnAutoCast").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    try {
      const eng = $("dubTtsEngine").value || "edge_tts";
      await apiFetch(`/api/jobs/${state.currentJobId}/voice-cast/auto-cast?engine=${encodeURIComponent(eng)}`, {
        method: "POST",
      });
      await reloadCurrentJob();
      toast(`จัดเสียงตัวละครอัตโนมัติสำหรับ ${eng} เรียบร้อย`, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("btnStartDubbing").addEventListener("click", startDubbingHandler);
  $("btnRunSeparate").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    try {
      await apiFetch(`/api/jobs/${state.currentJobId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stage: "separate" }),
      });
      toast("เริ่มแยกเสียงพูดจีนออกจาก BGM/SFX ด้วย Demucs แล้ว!", "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

document.addEventListener("DOMContentLoaded", init);
