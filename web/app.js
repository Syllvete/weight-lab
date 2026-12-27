"use strict";

const $ = (id) => document.getElementById(id);

const els = {
  modelSelect: $("model-select"),
  btnAddModel: $("btn-add-model"),
  btnSettings: $("btn-settings"),
  syncBadge: $("sync-badge"),
  jpState: $("jp-state"),
  progressTrack: $("progress-track"),
  progressFill: $("progress-fill"),
  canvas: $("brain-3d"),
  hudTopEyebrow: $("hud-top-eyebrow"),
  hudAnswer: $("hud-answer"),
  hudAlts: $("hud-alts"),
  hudGuide: $("hud-guide"),
  hudHealth: $("hud-health"),
  hudEdits: $("hud-edits"),
  btnHistoryToggle: $("btn-history-toggle"),
  historyPopover: $("history-popover"),
  histModelLabel: $("hist-model-label"),
  histBody: $("hist-body"),
  btnHistClear: $("btn-hist-clear"),
  btnHistClose: $("btn-hist-close"),
  btnGrabCluster: $("btn-grab-cluster"),
  btnFindKey: $("btn-find-key"),
  btnBoostConcept: $("btn-boost-concept"),
  btnErase: $("btn-erase"),
  hudHover: $("hud-hover"),
  btnModeConcept: $("btn-mode-concept"),
  promptA: $("prompt-a"),
  promptB: $("prompt-b"),
  isolateRow: $("isolate-row"),
  isolateLabel: $("isolate-label"),
  btnIsolate: $("btn-isolate"),
  btnRun: $("btn-run"),
  targetLabel: $("target-label"),
  btnClearSel: $("btn-clear-sel"),
  volReadout: $("vol-readout"),
  volSlider: $("vol-slider"),
  btnApply: $("btn-apply"),
  btnOff: $("btn-off"),
  btnUndo: $("btn-undo"),
  btnReset: $("btn-reset"),
  btnSave: $("btn-save"),
  // Export / Import dialog
  saveDialog: $("save-dialog"),
  saveForm: $("save-form"),
  saveName: $("save-name"),
  btnSavePatchSubmit: $("btn-save-patch-submit"),
  saveCancel: $("save-cancel"),
  patchSaveResult: $("patch-save-result"),
  patchSaveMsg: $("patch-save-msg"),
  patchDownloadLink: $("patch-download-link"),
  btnImportPatch: $("btn-import-patch"),
  importPatchFile: $("import-patch-file"),
  patchImportStatus: $("patch-import-status"),
  savedPatchesList: $("saved-patches-list"),
  exportModelName: $("export-model-name"),
  btnExportModel: $("btn-export-model"),
  exportModelStatus: $("export-model-status"),
  // Chat drawer
  btnChatToggle: $("btn-chat-toggle"),
  chatDrawer: $("chat-drawer"),
  chatTitleSolo: $("chat-title-solo"),
  chatModeSwitch: $("chat-mode-switch"),
  btnChatPatient: $("btn-chat-patient"),
  btnChatCopilot: $("btn-chat-copilot"),
  btnChatThreads: $("btn-chat-threads"),
  btnChatSys: $("btn-chat-sys"),
  btnChatClose: $("btn-chat-close"),
  btnChatClear: $("btn-chat-clear"),
  chatThreadsPane: $("chat-threads-pane"),
  chatThreadsCount: $("chat-threads-count"),
  chatThreadsList: $("chat-threads-list"),
  chatSysPane: $("chat-sys-pane"),
  chatTempSlider: $("chat-temp-slider"),
  chatTempReadout: $("chat-temp-readout"),
  chatSysPromptWrap: $("chat-sys-prompt-wrap"),
  chatSysPrompt: $("chat-sys-prompt"),
  chatSysSaved: $("chat-sys-saved"),
  chatLog: $("chat-log"),
  chatInput: $("chat-input"),
  btnChatSend: $("btn-chat-send"),
  // Settings modal
  settingsDialog: $("settings-dialog"),
  settingsClose: $("settings-close"),
  cfgModelDir: $("cfg-model-dir"),
  btnAddDir: $("btn-add-dir"),
  cfgDirsList: $("cfg-dirs-list"),
  hfRepoInput: $("hf-repo-input"),
  hfTokenInput: $("hf-token-input"),
  btnHfDownload: $("btn-hf-download"),
  btnHfSaveTok: $("btn-hf-save-tok"),
  hfStatus: $("hf-status"),
  hwDetectedSummary: $("hw-detected-summary"),
  hwDevice: $("hw-device"),
  hwDtype: $("hw-dtype"),
  hwThreads: $("hw-threads"),
  hwStatus: $("hw-status"),
  btnHwSave: $("btn-hw-save"),
  btnHwApply: $("btn-hw-apply"),
  kbMultiMod: $("kb-multi-mod"),
  kbList: $("kb-list"),
  kbStatus: $("kb-status"),
  btnKbReset: $("btn-kb-reset"),
  btnKbSave: $("btn-kb-save"),
  apiProvider: $("api-provider"),
  apiBaseUrl: $("api-base-url"),
  apiModel: $("api-model"),
  apiKey: $("api-key"),
  btnApiClearKey: $("btn-api-clear-key"),
  btnApiVerify: $("btn-api-verify"),
  apiVerifyStatus: $("api-verify-status"),
  mcpJsonBox: $("mcp-json-box"),
  mcpSkillPath: $("mcp-skill-path"),
  btnCopyMcp: $("btn-copy-mcp"),
  btnCopySkill: $("btn-copy-skill"),
};

const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const RING_NODES = 48;

const DEFAULT_KEYBINDS = {
  multi_select_mod: "shift",
  toggle_chat: "c",
  toggle_concept: "m",
  grab_circuit: "g",
  undo: "ctrl+z",
  apply: "ctrl+enter",
  focus_prompt: "/",
  open_settings: ",",
};

const KEYBIND_LABELS = [
  ["toggle_chat", "Toggle Chat Drawer"],
  ["toggle_concept", "Toggle Concept / Prompt Mode"],
  ["grab_circuit", "Grab Circuit Neurons"],
  ["undo", "Undo Last Weight Edit"],
  ["apply", "Apply Slider Strength"],
  ["focus_prompt", "Focus Prompt / Concept Input"],
  ["open_settings", "Open Settings"],
];

const state = {
  status: null,
  config: null,
  mcpInfo: null,
  hardwareInfo: null,
  keybinds: { ...DEFAULT_KEYBINDS },
  draftKeybinds: { ...DEFAULT_KEYBINDS },
  recordingKey: null,
  loadedModelName: null,
  copilotVerified: false,
  neurons: null,
  lens: null,
  cartograph: null,
  conceptMap: null,
  conceptMode: false,
  kl: null,
  isolateMode: false,
  busy: false,
  opEpoch: 0,
  syncVersion: -1,
  syncInFlight: false,
  selectedList: [],
  hovered: null,
  editedStack: [],
  editedKeys: new Set(),
  baselinePrompt: "",
  baselineTopWord: "",
  chatMode: "patient", // "patient" | "copilot"
  patientMessages: [],
  copilotMessages: [],
  patientThreadId: null,
  copilotThreadId: null,
  savedThreads: [],
  systemPrompt: "",
  chatTemp: Number(localStorage.getItem("weightlab_chat_temp") ?? "0.0") || 0.0,
  chatNonce: 0,
  guideMsg: "Type a sentence below, or switch to CONCEPT mode to map, boost, or erase an idea inside the model.",
  guideCrimson: false,

  cam: {
    yaw: 0.42,
    pitch: 0.3,
    targetYaw: 0.42,
    targetPitch: 0.3,
    zoom: 1.0,
    targetZoom: 1.0,
    dragging: false,
    moved: false,
    lastX: 0,
    lastY: 0,
    autoDrift: !REDUCED_MOTION,
  },
  rings3D: [],
  points3D: [],
  projected: [],
  pulsePhase: 0,
};

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  return data;
}

function truncateLabel(text, maxLen) {
  const s = String(text || "").trim();
  if (s.length <= maxLen) return s;
  return `${s.slice(0, Math.max(1, maxLen - 1))}…`;
}

function modLabel() {
  const m = state.keybinds.multi_select_mod || "shift";
  return m === "ctrl" ? "Ctrl" : m === "alt" ? "Alt" : "Shift";
}

function defaultHoverHint() {
  return `drag to spin · scroll to zoom · click ◆ to select · ${modLabel().toLowerCase()}+click to multi-select`;
}

function isMultiModEvent(ev) {
  const m = state.keybinds.multi_select_mod || "shift";
  if (m === "ctrl") return Boolean(ev.ctrlKey || ev.metaKey);
  if (m === "alt") return Boolean(ev.altKey);
  return Boolean(ev.shiftKey);
}

function cleanTokenStr(tok) {
  if (!tok) return "";
  let s = String(tok);
  if ((s.startsWith("'") && s.endsWith("'")) || (s.startsWith('"') && s.endsWith('"'))) {
    s = s.slice(1, -1);
  }
  return s.replace(/\\n/g, "↵").replace(/\\t/g, "→").trim() || "␣";
}

function formatTimeAgo(ts) {
  if (!ts) return "";
  const sec = Math.max(0, Math.round(Date.now() / 1000 - ts));
  if (sec < 60) return `${sec}s ago`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
  if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
  return `${Math.floor(sec / 86400)}d ago`;
}

function modeMatchedNeurons() {
  if (!state.neurons) return null;
  const isConcept = Boolean(state.neurons.prompt_a && String(state.neurons.prompt_a).startsWith("concept:"));
  return isConcept === state.conceptMode ? state.neurons : null;
}

function setGuide(msg, crimson = false) {
  state.guideMsg = msg;
  state.guideCrimson = crimson;
  els.hudGuide.textContent = msg;
  els.hudGuide.classList.toggle("is-crimson", crimson);
}

function updateProgressBar(statusObj) {
  const prog = statusObj?.progress;
  const busy = Boolean(statusObj?.busy || state.busy);
  if (!busy && (!prog || !prog.active)) {
    els.progressTrack.hidden = true;
    els.progressFill.style.width = "0%";
    return;
  }
  els.progressTrack.hidden = false;
  if (prog && prog.active && prog.total > 0) {
    const pct = Math.max(4, Math.min(100, Number(prog.pct) || 0));
    els.progressFill.style.width = `${pct}%`;
    const elapsed = statusObj?.busy_elapsed_s ? ` · ${statusObj.busy_elapsed_s}s` : "";
    els.syncBadge.textContent = `${String(prog.stage || "work").toUpperCase()} ${prog.current}/${prog.total} · ${pct}%${elapsed}`;
    if (prog.detail) els.hudHover.textContent = prog.detail;
  } else {
    const elapsed = Number(statusObj?.busy_elapsed_s || 0);
    const estPct = Math.min(92, Math.max(12, Math.round(14 + elapsed * 7)));
    els.progressFill.style.width = `${estPct}%`;
    if (statusObj?.busy_op) {
      els.syncBadge.textContent = `WORKING: ${statusObj.busy_op}${elapsed > 0 ? ` · ${elapsed}s` : ""}`;
    }
  }
}

function setBusy(jpLabel, hoverText) {
  const wasBusy = state.busy;
  state.busy = Boolean(jpLabel);
  if (wasBusy && !state.busy) state.opEpoch += 1;
  els.jpState.textContent = jpLabel ? `重み空間 . . . ${jpLabel}` : "重み空間 . . . 待機中";
  if (hoverText) {
    els.hudHover.textContent = hoverText;
  } else if (!state.busy && !state.hovered && !els.hudHover.textContent.startsWith("Error:")) {
    els.hudHover.textContent = state.conceptMode && state.conceptMap
      ? "drag to spin · scroll to zoom · crimson rings show where this concept lives"
      : defaultHoverHint();
  }
  updateProgressBar(state.busy ? { busy: true, busy_op: state.status?.busy_op, progress: state.status?.progress } : null);
  const lock = state.busy;
  for (const el of [
    els.modelSelect, els.btnAddModel, els.btnSettings, els.btnRun, els.btnIsolate,
    els.btnModeConcept, els.btnGrabCluster, els.btnFindKey, els.btnBoostConcept,
    els.btnErase, els.btnChatSend, els.btnChatClear, els.btnChatPatient,
    els.btnChatCopilot, els.btnChatThreads,
  ]) {
    el.disabled = lock;
  }
  const hasSel = state.selectedList.length > 0;
  const isLoaded = Boolean(state.status?.loaded);
  const hasEdits = Boolean(isLoaded && (state.status?.undo_depth || 0) > 0);
  els.btnApply.disabled = lock || !hasSel;
  els.btnOff.disabled = lock || !hasSel;
  els.btnUndo.disabled = lock || !hasEdits;
  els.btnReset.disabled = lock || !hasEdits;
  els.btnSave.disabled = lock || !isLoaded;
}

function syncSliderUI() {
  const s = els.volSlider;
  const val = Number(s.value);
  const word = val === 0 ? "off" : val === 100 ? "normal" : val < 0 ? "flipped" : val > 100 ? "boosted" : "quieter";
  s.setAttribute("aria-valuetext", `${val} percent (${word})`);
  const extreme = val <= -50 || val >= 200;
  els.volReadout.textContent = extreme ? `${val}% · extreme` : `${val}%`;
  els.volReadout.classList.toggle("crimson", val <= 0 || val >= 200);
}

function syncTempUI() {
  const val = Number(els.chatTempSlider.value);
  state.chatTemp = Math.max(0, Math.min(1.5, Number.isFinite(val) ? val : 0));
  localStorage.setItem("weightlab_chat_temp", state.chatTemp.toFixed(1));
  const tag = state.chatTemp === 0
    ? "deterministic"
    : state.chatTemp <= 0.4
      ? "focused"
      : state.chatTemp <= 0.9
        ? "natural"
        : "wild";
  els.chatTempReadout.textContent = `${state.chatTemp.toFixed(1)} · ${tag}`;
  els.chatTempReadout.classList.toggle("crimson", state.chatTemp >= 1.1);
}

function syncEditedSet() {
  const set = new Set();
  for (const batch of state.editedStack) {
    for (const k of batch) if (k) set.add(k);
  }
  state.editedKeys = set;
}

function refreshSelectionUI() {
  const list = state.selectedList;
  els.btnClearSel.hidden = list.length === 0;
  if (list.length === 0) {
    els.targetLabel.textContent = `Click ◆ to select (${modLabel()}+click for cluster) or GRAB CIRCUIT`;
    els.targetLabel.classList.remove("crimson");
  } else if (list.length === 1) {
    els.targetLabel.textContent = list[0].label;
    els.targetLabel.classList.toggle("crimson", Boolean(list[0].isCausal));
  } else {
    const layers = new Set(list.map((x) => x.layer));
    els.targetLabel.textContent = `${list.length} spots selected across ${layers.size} layer${layers.size === 1 ? "" : "s"}`;
    els.targetLabel.classList.toggle("crimson", list.some((x) => x.isCausal));
  }
  els.btnApply.disabled = state.busy || list.length === 0;
  els.btnOff.disabled = state.busy || list.length === 0;
}

function clearSelection() {
  state.selectedList = [];
  refreshSelectionUI();
}

function focusCameraOnLayer(layerIdx) {
  const nL = state.neurons?.layers?.length || 1;
  const u = nL > 1 ? (layerIdx / (nL - 1)) * 2 - 1 : 0;
  state.cam.targetPitch = Math.max(-0.85, Math.min(0.85, -u * 0.55));
  state.cam.autoDrift = false;
}

function syncCopilotVisibility() {
  const on = Boolean(state.copilotVerified);
  els.chatTitleSolo.hidden = on;
  els.chatModeSwitch.hidden = !on;
  if (!on && state.chatMode === "copilot") {
    state.chatMode = "patient";
  }
  els.btnChatPatient.classList.toggle("is-active", state.chatMode === "patient");
  els.btnChatCopilot.classList.toggle("is-active", state.chatMode === "copilot");
  els.chatInput.placeholder = state.chatMode === "copilot"
    ? "Ask Co-Pilot to inspect or tweak the model..."
    : "Ask the model anything...";
  const isPat = state.chatMode === "patient";
  els.btnChatSys.hidden = !isPat;
  if (!isPat) els.chatSysPane.hidden = true;
}

function updateHUD() {
  const st = state.status;
  if (st && typeof st.copilot_verified === "boolean") {
    state.copilotVerified = st.copilot_verified;
  }
  syncCopilotVisibility();

  const isLoaded = Boolean(st?.loaded);
  const depth = st?.undo_depth || 0;
  const chg = st?.changed_params || 0;
  els.hudEdits.textContent = depth > 0 ? `${depth} (${chg.toLocaleString()} weights)` : "0";
  els.hudEdits.classList.toggle("crimson", depth > 0);
  els.btnUndo.disabled = state.busy || depth === 0;
  els.btnReset.disabled = state.busy || depth === 0;
  els.btnSave.disabled = state.busy || !isLoaded;

  const kl = state.kl;
  if (!st?.patched) {
    els.hudHealth.textContent = "HEALTHY";
    els.hudHealth.className = "bright";
    els.hudHealth.title = "Unmodified baseline brain";
  } else if (!kl) {
    els.hudHealth.textContent = "MODIFIED";
    els.hudHealth.className = "bright";
    els.hudHealth.title = "Weights edited — health check pending";
  } else if (kl.nan_detected || typeof kl.mean_kl !== "number" || !Number.isFinite(kl.mean_kl)) {
    els.hudHealth.textContent = "BROKEN — HIT UNDO";
    els.hudHealth.className = "crimson";
    els.hudHealth.title = "Weights produced NaN/Inf — hit UNDO or RESET";
  } else if (kl.mean_kl >= 1.5 || (typeof kl.max_kl === "number" && kl.max_kl >= 4.0)) {
    els.hudHealth.textContent = "DAMAGED";
    els.hudHealth.className = "crimson";
    els.hudHealth.title = `Heavy drift (mean KL ${kl.mean_kl.toFixed(3)}, max ${typeof kl.max_kl === "number" ? kl.max_kl.toFixed(2) : "?"}) — fluency may break`;
  } else if (kl.mean_kl >= 0.06) {
    els.hudHealth.textContent = "SHIFTED";
    els.hudHealth.className = "bright";
    els.hudHealth.title = `Personality/tone shifted (mean KL ${kl.mean_kl.toFixed(3)}) — fluent`;
  } else {
    els.hudHealth.textContent = "HEALTHY";
    els.hudHealth.className = "bright";
    els.hudHealth.title = `Surgical edit (mean KL ${kl.mean_kl.toFixed(4)}) — baseline intact`;
  }

  const cm = state.conceptMap;
  if (state.conceptMode) {
    els.hudTopEyebrow.textContent = "MAPPED CONCEPT IN NEURAL NET";
    els.btnFindKey.hidden = true;
    els.btnBoostConcept.hidden = false;
    if (cm) {
      els.hudAnswer.textContent = `"${cm.concept}"`;
      els.hudAnswer.className = "hud-big crimson";
      const peaks = (cm.peak_layers || []).map((l) => `L${l}`).join(", ");
      const posWords = (cm.decoded_positive || []).slice(0, 5).join(" · ");
      const oppWords = (cm.decoded_opposite || []).slice(0, 3).join(" · ");
      els.hudAlts.textContent = `peaks: ${peaks}${posWords ? `  //  encodes: ${posWords}` : ""}${oppWords ? `  //  opposite: ${oppWords}` : ""}`;
      const shortC = truncateLabel(cm.concept, 16);
      const grabC = truncateLabel(cm.concept, 18);
      els.btnBoostConcept.textContent = `BOOST "${shortC}"`;
      els.btnErase.textContent = `ERASE "${shortC}"`;
      const nCirc = (modeMatchedNeurons()?.top_mlp_neurons || []).length;
      els.btnGrabCluster.textContent = nCirc > 0 ? `GRAB ALL "${grabC}" (${nCirc})` : "GRAB CIRCUIT";
    } else {
      els.hudAnswer.textContent = "READY TO MAP";
      els.hudAnswer.className = "hud-big";
      els.hudAlts.textContent = "Type any concept below (e.g. happy, pirate, formal) and press MAP.";
      els.btnBoostConcept.textContent = "BOOST CONCEPT";
      els.btnErase.textContent = "ERASE CONCEPT";
      els.btnGrabCluster.textContent = "GRAB CIRCUIT";
    }
  } else {
    els.hudTopEyebrow.textContent = "AI THINKS NEXT WORD IS";
    els.btnFindKey.hidden = false;
    els.btnBoostConcept.hidden = true;
    els.btnErase.textContent = "ERASE CONCEPT";
    const nCirc = (modeMatchedNeurons()?.top_mlp_neurons || []).length;
    els.btnGrabCluster.textContent = nCirc > 0 ? `GRAB CIRCUIT (${Math.min(24, nCirc)})` : "GRAB CIRCUIT";
    const traj = state.lens?.trajectory;
    if (traj && traj.length > 0) {
      const last = traj[traj.length - 1];
      const top = last.top?.[0];
      if (last.nan_detected || !top) {
        els.hudAnswer.textContent = "BROKEN";
        els.hudAnswer.className = "hud-big crimson";
        els.hudAlts.textContent = "Hit UNDO or RESET to restore the model.";
        els.btnFindKey.textContent = "FIND KEY LAYER";
      } else {
        const tok = cleanTokenStr(top.token);
        const pct = Math.round((top.prob || 0) * 100);
        const curPrompt = els.promptA.value.trim();
        const shifted = Boolean(state.baselineTopWord && curPrompt === state.baselinePrompt && st?.patched && tok !== state.baselineTopWord);
        els.hudAnswer.textContent = `${tok} (${pct}%)`;
        els.hudAnswer.className = shifted ? "hud-big crimson" : "hud-big";
        const alts = (last.top || []).slice(1, 4).map((t) => `${cleanTokenStr(t.token)} ${Math.round((t.prob || 0) * 100)}%`);
        els.hudAlts.textContent = alts.length ? `also considering: ${alts.join(" · ")}` : "";
        els.btnFindKey.textContent = `FIND "${truncateLabel(tok, 14)}" LAYER`;
      }
    } else {
      els.hudAnswer.textContent = ". . .";
      els.hudAnswer.className = "hud-big";
      els.hudAlts.textContent = "";
      els.btnFindKey.textContent = "FIND KEY LAYER";
    }
  }
  els.hudGuide.textContent = state.guideMsg;
  els.hudGuide.classList.toggle("is-crimson", state.guideCrimson);
}

// ==================== 3D WEIGHT-SCULPTED NEURAL ORB ====================

function getCausalLayers() {
  const map = new Map();
  if (state.conceptMode && state.conceptMap?.peak_layers) {
    for (const li of state.conceptMap.peak_layers) map.set(li, 50);
  } else if (state.cartograph?.causal_ranking) {
    for (const r of state.cartograph.causal_ranking) {
      const prev = map.get(r.layer) || 0;
      if ((r.recovery_pct ?? 0) > prev) map.set(r.layer, r.recovery_pct ?? 0);
    }
  }
  return map;
}

function rebuild3DOrb() {
  state.rings3D = [];
  state.points3D = [];
  state.projected = [];
  state.hovered = null;

  const layers = state.neurons?.layers;
  if (!layers || layers.length === 0) return;

  const isContrast = state.neurons.mode === "contrastive";
  const causal = getCausalLayers();
  const sig = state.status?.shape_signature || {};
  const harm = sig.harmonics || [0.16, 0.14, 0.12, 0.1];
  const twist = sig.twist ?? 0.45;
  const shells = sig.shells || [];
  const nL = layers.length;

  for (let li = 0; li < nL; li++) {
    const L = layers[li];
    const bins = (isContrast && L.diff_bins) ? L.diff_bins : (L.bins || []);
    const peakIdxs = (isContrast && L.diff_bin_peak_indices) ? L.diff_bin_peak_indices : (L.bin_peak_indices || []);
    const peakVals = (isContrast && L.diff_bin_peak_z) ? L.diff_bin_peak_z : (L.bin_peak_vals || []);
    const layerStrength = typeof L.layer_strength === "number" ? L.layer_strength : 1.0;
    const isCausal = causal.has(L.layer);
    const sh = shells[li] || {};
    const shR = Number.isFinite(sh.r_scale) ? sh.r_scale : (Number.isFinite(sh.r) ? sh.r : 1.0);
    const shA = Number.isFinite(sh.a) ? sh.a : (Number.isFinite(sh.phase) ? sh.phase : 0.0);
    const shB = Number.isFinite(sh.b) ? sh.b : (Number.isFinite(sh.tilt) ? sh.tilt : 0.0);
    const shC = Number.isFinite(sh.c) ? sh.c : (Number.isFinite(sh.pinch) ? sh.pinch : 0.0);
    const shSkew = Number.isFinite(sh.skew) ? sh.skew : 0.0;

    const t = nL > 1 ? li / (nL - 1) : 0.5;
    const phi = 0.28 + t * (Math.PI - 0.56);
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);

    const ringPts = [];
    const nBins = bins.length || 1;
    for (let k = 0; k < RING_NODES; k++) {
      const bStart = Math.floor((k * nBins) / RING_NODES);
      const bEnd = Math.max(bStart + 1, Math.floor(((k + 1) * nBins) / RING_NODES));
      let bestB = bStart;
      let bestVal = -1;
      for (let b = bStart; b < bEnd && b < nBins; b++) {
        if ((bins[b] || 0) > bestVal) {
          bestVal = bins[b] || 0;
          bestB = b;
        }
      }
      const energy = Math.min(1, Math.max(0, bestVal * (0.28 + 0.72 * layerStrength)));
      const neuronIdx = peakIdxs[bestB] ?? bestB;
      const key = `${L.layer}:${neuronIdx}`;
      const theta = (k / RING_NODES) * Math.PI * 2 + twist * (t - 0.5);

      const lobe1 = (harm[0] || 0) * Math.sin(2 * theta + shA * 2.2 + phi * 1.4);
      const lobe2 = (harm[1] || 0) * Math.cos(3 * theta - phi * 2.1 + shB * 2.4);
      const lobe3 = (harm[2] || 0) * Math.sin(4 * theta + phi * 2.7 - shC * 2.2);
      const lobe4 = (harm[3] || 0) * Math.cos(2 * phi + shSkew * 2.5);
      const R = Math.max(0.54, Math.min(1.48, shR * (1.0 + lobe1 + lobe2 + lobe3 + lobe4) + energy * 0.16));

      const x = R * sinPhi * Math.cos(theta);
      const y = R * cosPhi * 0.92;
      const z = R * sinPhi * Math.sin(theta);

      const pt = {
        key,
        layer: L.layer,
        neuronIdx,
        param: L.mlp_param,
        x, y, z,
        energy,
        rawVal: peakVals[bestB] ?? 0,
        isCausal,
        isEdited: Boolean(L.edited) || state.editedKeys.has(key),
        nan: Boolean(L.nan_detected),
      };
      ringPts.push(pt);
      state.points3D.push(pt);
    }
    state.rings3D.push({ layer: L.layer, isCausal, isEdited: Boolean(L.edited), pts: ringPts });
  }
}

function projectPoint(pt, cx, cy, scale, cosY, sinY, cosP, sinP) {
  const x1 = pt.x * cosY - pt.z * sinY;
  const z1 = pt.x * sinY + pt.z * cosY;
  const y2 = pt.y * cosP - z1 * sinP;
  const z2 = pt.y * sinP + z1 * cosP;
  const camDist = 3.55;
  const depth = camDist - z2;
  const persp = camDist / Math.max(0.7, depth);
  return {
    pt,
    sx: cx + x1 * scale * persp,
    sy: cy - y2 * scale * persp,
    s: scale * persp,
    depth,
    depthNorm: Math.max(0, Math.min(1, (z2 + 1.45) / 2.9)),
  };
}

function drawDiamond(ctx, x, y, r) {
  ctx.beginPath();
  ctx.moveTo(x, y - r);
  ctx.lineTo(x + r, y);
  ctx.lineTo(x, y + r);
  ctx.lineTo(x - r, y);
  ctx.closePath();
}

function render3D() {
  const canvas = els.canvas;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  if (state.rings3D.length === 0) return;

  const cam = state.cam;
  if (cam.autoDrift && !cam.dragging) cam.targetYaw += 0.0018;
  cam.yaw += (cam.targetYaw - cam.yaw) * 0.14;
  cam.pitch += (cam.targetPitch - cam.pitch) * 0.14;
  cam.zoom += (cam.targetZoom - cam.zoom) * 0.14;
  state.pulsePhase += 0.04;

  const cx = w * 0.5;
  const cy = h * 0.51;
  const scale = Math.min(w, h) * 0.34 * cam.zoom;
  const cosY = Math.cos(cam.yaw);
  const sinY = Math.sin(cam.yaw);
  const cosP = Math.cos(cam.pitch);
  const sinP = Math.sin(cam.pitch);

  const selKeySet = new Set(state.selectedList.map((s) => s.key));
  const selSubLayers = new Set(state.selectedList.filter((s) => s.isSublayer).map((s) => s.layer));

  const ringProj = [];
  const projAll = [];
  for (const ring of state.rings3D) {
    const ptsP = ring.pts.map((pt) => projectPoint(pt, cx, cy, scale, cosY, sinY, cosP, sinP));
    ringProj.push({ ring, pts: ptsP });
    for (const p of ptsP) projAll.push(p);
  }

  ctx.lineWidth = 0.85;
  for (const { ring, pts } of ringProj) {
    const isHotRing = ring.isCausal || ring.isEdited || selSubLayers.has(ring.layer);
    for (let k = 0; k < pts.length; k++) {
      const a = pts[k];
      const b = pts[(k + 1) % pts.length];
      const dn = (a.depthNorm + b.depthNorm) * 0.5;
      const baseA = isHotRing ? 0.36 : 0.14;
      const alpha = baseA * (0.16 + 0.84 * dn * dn);
      ctx.strokeStyle = isHotRing
        ? `rgba(201, 68, 68, ${alpha.toFixed(3)})`
        : `rgba(216, 216, 226, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    }
  }

  for (let m = 0; m < RING_NODES; m += 6) {
    for (let ri = 0; ri < ringProj.length - 1; ri++) {
      const a = ringProj[ri].pts[m];
      const b = ringProj[ri + 1].pts[m];
      if (!a || !b) continue;
      const dn = (a.depthNorm + b.depthNorm) * 0.5;
      const alpha = 0.08 * (0.12 + 0.88 * dn * dn);
      ctx.strokeStyle = `rgba(216, 216, 226, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    }
  }

  projAll.sort((a, b) => b.depth - a.depth);
  state.projected = projAll;

  const pulse = REDUCED_MOTION ? 1.0 : (0.88 + 0.12 * Math.sin(state.pulsePhase));

  for (let i = 0; i < projAll.length; i++) {
    const { pt, sx, sy, s, depthNorm } = projAll[i];
    if (sx < -24 || sx > w + 24 || sy < -24 || sy > h + 24) continue;

    const isSel = selKeySet.has(pt.key);
    const isSelSub = selSubLayers.has(pt.layer) && pt.energy > 0.38;
    const isHov = state.hovered && state.hovered.key === pt.key;
    const isCrimson = pt.nan || pt.isEdited || pt.isCausal || isSelSub;
    const fog = 0.16 + 0.84 * (depthNorm * depthNorm);
    const r = Math.max(1.1, Math.min(7.2, (0.011 + pt.energy * 0.029) * s * (0.6 + 0.58 * depthNorm)));

    if (isCrimson) {
      const alpha = Math.min(1, (0.4 + pt.energy * 0.6) * fog * pulse);
      if (pt.energy > 0.4 && depthNorm > 0.35) {
        drawDiamond(ctx, sx, sy, r * 2.0);
        ctx.fillStyle = `rgba(201, 68, 68, ${(0.15 * fog * pulse).toFixed(3)})`;
        ctx.fill();
      }
      drawDiamond(ctx, sx, sy, Math.max(2.3, r * 1.15));
      ctx.fillStyle = `rgba(201, 68, 68, ${alpha.toFixed(3)})`;
      ctx.fill();
    } else if (pt.energy > 0.34) {
      const lum = Math.round(105 + pt.energy * 150 * (0.55 + 0.45 * depthNorm));
      const alpha = Math.min(0.98, (0.22 + pt.energy * 0.78) * fog);
      drawDiamond(ctx, sx, sy, r * 1.08);
      ctx.fillStyle = `rgba(${lum}, ${lum}, ${Math.min(255, lum + 6)}, ${alpha.toFixed(3)})`;
      ctx.fill();
      if (pt.energy > 0.72 && depthNorm > 0.52) {
        const tick = r * 2.0;
        ctx.strokeStyle = `rgba(242, 242, 242, ${(0.28 * fog).toFixed(3)})`;
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(sx - tick, sy); ctx.lineTo(sx + tick, sy);
        ctx.moveTo(sx, sy - tick); ctx.lineTo(sx, sy + tick);
        ctx.stroke();
      }
    } else {
      const alpha = (0.14 + pt.energy * 0.38) * fog;
      const lum = Math.round(135 + depthNorm * 95);
      ctx.fillStyle = `rgba(${lum}, ${lum}, ${lum + 6}, ${Math.min(0.75, alpha).toFixed(3)})`;
      const dot = Math.max(1.2, r * 0.85);
      ctx.fillRect(sx - dot / 2, sy - dot / 2, dot, dot);
    }

    if (isSel || isHov) {
      const rBox = Math.max(8, r * 2.4);
      drawDiamond(ctx, sx, sy, rBox);
      ctx.strokeStyle = isSel ? "#c94444" : "#f2f2f2";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }
}

function hitTest3D(mx, my) {
  let best = null;
  let bestDist = 14;
  for (let i = state.projected.length - 1; i >= 0; i--) {
    const item = state.projected[i];
    if (item.depthNorm < 0.35) continue;
    const d = Math.hypot(item.sx - mx, item.sy - my);
    if (d < bestDist) {
      bestDist = d;
      best = item.pt;
      if (d < 5) break;
    }
  }
  return best;
}

els.canvas.addEventListener("pointerdown", (ev) => {
  if (isMultiModEvent(ev)) ev.preventDefault();
  state.cam.dragging = true;
  state.cam.moved = false;
  state.cam.autoDrift = false;
  state.cam.lastX = ev.clientX;
  state.cam.lastY = ev.clientY;
  els.canvas.setPointerCapture(ev.pointerId);
});

els.canvas.addEventListener("pointermove", (ev) => {
  const rect = els.canvas.getBoundingClientRect();
  const mx = ev.clientX - rect.left;
  const my = ev.clientY - rect.top;
  if (state.cam.dragging) {
    const dx = ev.clientX - state.cam.lastX;
    const dy = ev.clientY - state.cam.lastY;
    if (Math.abs(dx) + Math.abs(dy) > 2) state.cam.moved = true;
    state.cam.targetYaw += dx * 0.008;
    state.cam.targetPitch = Math.max(-1.25, Math.min(1.25, state.cam.targetPitch + dy * 0.008));
    state.cam.lastX = ev.clientX;
    state.cam.lastY = ev.clientY;
    return;
  }
  const hit = hitTest3D(mx, my);
  state.hovered = hit;
  els.canvas.style.cursor = hit ? "pointer" : "grab";
  if (!state.busy) {
    if (hit) {
      els.hudHover.textContent = `Layer ${hit.layer} · Spot #${hit.neuronIdx} · activity ${Math.round(hit.energy * 100)}% (click to select, ${modLabel()}+click to multi-select)`;
    } else {
      els.hudHover.textContent = defaultHoverHint();
    }
  }
});

els.canvas.addEventListener("pointerup", (ev) => {
  const wasDrag = state.cam.moved;
  state.cam.dragging = false;
  if (els.canvas.hasPointerCapture(ev.pointerId)) {
    els.canvas.releasePointerCapture(ev.pointerId);
  }
  if (!wasDrag) {
    const rect = els.canvas.getBoundingClientRect();
    const hit = hitTest3D(ev.clientX - rect.left, ev.clientY - rect.top);
    if (hit && hit.param) {
      const entry = {
        key: hit.key,
        layer: hit.layer,
        neuronIdx: hit.neuronIdx,
        param: hit.param,
        isCausal: hit.isCausal,
        isSublayer: false,
        label: `Layer ${hit.layer} · Spot #${hit.neuronIdx}`,
      };
      if (isMultiModEvent(ev)) {
        state.selectedList = state.selectedList.filter((s) => !s.isSublayer);
        const idx = state.selectedList.findIndex((s) => s.key === hit.key);
        if (idx >= 0) {
          state.selectedList.splice(idx, 1);
        } else {
          state.selectedList.push(entry);
        }
      } else {
        if (state.selectedList.length === 1 && state.selectedList[0].key === hit.key) {
          state.selectedList = [];
        } else {
          state.selectedList = [entry];
        }
      }
      refreshSelectionUI();
    }
  }
});

els.canvas.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const delta = Math.sign(ev.deltaY) * 0.1;
  state.cam.targetZoom = Math.max(0.55, Math.min(2.4, state.cam.targetZoom - delta));
}, { passive: false });

function animate() {
  render3D();
  requestAnimationFrame(animate);
}

// ==================== MODELS, SCANNING & SURGERY ====================

async function bumpSyncVer() {
  try {
    const s = await api("GET", "/sync");
    if (typeof s.version === "number") state.syncVersion = s.version;
  } catch {}
}

async function refreshModelsAndStatus() {
  const [models, st] = await Promise.all([api("GET", "/models"), api("GET", "/status")]);
  state.status = st;
  state.loadedModelName = st?.model_name || null;
  if (typeof st?.copilot_verified === "boolean") state.copilotVerified = st.copilot_verified;

  els.modelSelect.textContent = "";
  if (!st?.loaded || models.length === 0) {
    const ph = document.createElement("option");
    ph.value = "";
    ph.textContent = models.length === 0 ? "NO MODELS FOUND — CLICK + ADD" : "SELECT MODEL";
    ph.disabled = true;
    ph.selected = true;
    els.modelSelect.appendChild(ph);
  }
  const speedTag = (name, gb) => {
    const low = name.toLowerCase();
    if (low.includes("qwen3.5")) return "slow CPU";
    if (gb <= 0.8) return "fast";
    if (gb <= 2.5) return "med";
    return "heavy";
  };
  for (const m of models) {
    const opt = document.createElement("option");
    opt.value = m.path;
    opt.dataset.name = m.name;
    const devSuffix = st?.loaded && m.loaded && st.device ? ` · ${st.device}` : "";
    opt.textContent = `${m.name} · ${m.size_gb} GB · ${speedTag(m.name, m.size_gb)}${devSuffix}`;
    opt.selected = Boolean(st?.loaded && m.loaded);
    els.modelSelect.appendChild(opt);
  }
  updateHUD();
  return models;
}

async function runMapConcept(skipBusy = false, preserveGuide = false) {
  if (state.busy && !skipBusy) return;
  const concept = els.promptA.value.trim();
  if (!concept) {
    updateHUD();
    if (!skipBusy) setBusy(null);
    return;
  }
  const opposite = state.isolateMode ? (els.promptB.value.trim() || null) : null;
  setBusy("概念解析中", `Mapping "${concept}" across 6 contexts...`);
  try {
    const res = await api("POST", "/map_concept", { concept, opposite, top_k: 64 });
    state.conceptMap = res;
    state.neurons = res.neurons;
    state.cartograph = null;
    state.status = await api("GET", "/status");
    await bumpSyncVer();
    rebuild3DOrb();
    if (res.peak_layers && res.peak_layers.length) {
      focusCameraOnLayer(res.peak_layers[0]);
    }
    if (!preserveGuide) {
      const peaks = (res.peak_layers || []).map((l) => `L${l}`).join(", ");
      setGuide(
        `Mapped "${res.concept}" (${res.elapsed_s}s) — peaks in ${peaks}. Click BOOST or ERASE, or GRAB ALL "${truncateLabel(res.concept, 18)}" (${res.circuit_size || 0}).`,
        true,
      );
    }
    updateHUD();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

async function runSteerConcept(directionSign) {
  if (state.busy) return;
  if (!state.conceptMap) {
    await runMapConcept();
    if (!state.conceptMap) return;
  }
  const concept = state.conceptMap.concept;
  const rawSlider = Math.abs(Number(els.volSlider.value) || 0) / 100;
  const mag = Math.max(0.8, Math.min(2.2, rawSlider > 0.1 ? rawSlider : 1.0));
  const strength = directionSign > 0 ? mag : -Math.max(1.15, mag);
  setBusy("性格調整中", `${directionSign > 0 ? "Boosting" : "Erasing"} "${concept}" in weights...`);
  try {
    const res = await api("POST", "/steer_concept", { strength });
    const steeredLayers = new Set(res.layers || []);
    if (state.neurons?.layers) {
      for (const L of state.neurons.layers) {
        if (steeredLayers.has(L.layer)) L.edited = true;
      }
    }
    if (res?.mode !== "noop") {
      state.editedStack.push([]);
      syncEditedSet();
    }
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    await bumpSyncVer();
    const layersStr = (res.layers || []).map((l) => `L${l}`).join(", ");
    setGuide(
      directionSign > 0
        ? `Boosted "${concept}" (+${mag.toFixed(1)}x) across ${layersStr}. Open CHAT to test, or hit UNDO.`
        : `Dual-erased "${concept}" from memory and attention across ${layersStr}. Open CHAT to test, or hit UNDO.`,
      true,
    );
    updateHUD();
    rebuild3DOrb();
    if (!els.historyPopover.hidden) await loadHistoryPopover();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

async function runPrimaryAction(skipBusy = false, preserveGuide = false) {
  if (state.conceptMode) return runMapConcept(skipBusy, preserveGuide);
  return runScan(skipBusy, preserveGuide);
}

async function runScan(skipBusy = false, preserveGuide = false) {
  if (state.busy && !skipBusy) return;
  const pa = els.promptA.value.trim();
  const pb = state.isolateMode ? (els.promptB.value.trim() || null) : null;
  if (!pa) {
    updateHUD();
    if (!skipBusy) setBusy(null);
    return;
  }
  if (state.cartograph && state.cartograph.good_prompt !== pa) {
    state.cartograph = null;
  }
  setBusy("スキャン中", "Scanning 3D orb...");
  try {
    const res = await api("POST", "/scan", { prompt_a: pa, prompt_b: pb, top_k: 24, lens_top_k: 4 });
    state.neurons = res.neurons;
    state.lens = res.lens;
    state.status = await api("GET", "/status");
    const traj = state.lens?.trajectory;
    const topWord = cleanTokenStr(traj?.[traj.length - 1]?.top?.[0]?.token || "");
    if (!state.status?.patched && topWord) {
      state.baselinePrompt = pa;
      state.baselineTopWord = topWord;
    } else if (pa !== state.baselinePrompt) {
      state.baselinePrompt = "";
      state.baselineTopWord = "";
    }
    await bumpSyncVer();
    rebuild3DOrb();
    if (!preserveGuide) {
      if (state.status?.patched && state.baselineTopWord && pa === state.baselinePrompt && topWord && topWord !== state.baselineTopWord) {
        setGuide(`Surgery shifted next word: "${state.baselineTopWord}" -> "${topWord}" (${res.elapsed_s}s).`, true);
      } else if (state.selectedList.length === 0 && topWord) {
        setGuide(`Scanned in ${res.elapsed_s}s -> "${topWord}". Click ◆ to select (${modLabel()}+click for cluster) or press GRAB CIRCUIT.`);
      }
    }
    updateHUD();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

function buildAutoContrastPrompt(pa) {
  if (/france/i.test(pa)) return pa.replace(/france/ig, "Japan");
  if (/japan/i.test(pa)) return pa.replace(/japan/ig, "France");
  return "In general, the most common answer is";
}

function grabTopCluster() {
  if (state.busy) return;
  const matched = modeMatchedNeurons();
  const feats = matched?.top_mlp_neurons || [];
  if (!feats.length) {
    setGuide(state.conceptMode ? "Press MAP first to find neurons for your concept." : "Press ASK first to scan active neurons.");
    return;
  }
  const maxPick = state.conceptMode ? 64 : 24;
  const picked = [];
  const seen = new Set();
  for (const f of feats) {
    if (!f.param) continue;
    const key = `${f.layer}:${f.index}`;
    if (seen.has(key)) continue;
    seen.add(key);
    picked.push({
      key,
      layer: f.layer,
      neuronIdx: f.index,
      param: f.param,
      isCausal: false,
      isSublayer: false,
      label: `Layer ${f.layer} · Spot #${f.index}`,
    });
    if (picked.length >= maxPick) break;
  }
  state.selectedList = picked;
  refreshSelectionUI();
  if (picked.length) {
    focusCameraOnLayer(picked[0].layer);
    const cname = state.conceptMode && state.conceptMap ? `"${state.conceptMap.concept}"` : "active";
    setGuide(`Grabbed ${picked.length} selective ${cname} neurons. Gentle edits live near 50%–160%; extremes (-100% / 250%) push hard.`, true);
  }
}

async function runAutoFindKey() {
  if (state.busy) return;
  const pa = els.promptA.value.trim();
  if (!pa) return;
  const pb = (state.isolateMode && els.promptB.value.trim()) ? els.promptB.value.trim() : buildAutoContrastPrompt(pa);
  els.promptB.value = pb;
  setBusy("原因探索中", "Testing layers to locate causal circuit...");
  try {
    state.cartograph = await api("POST", "/cartograph", { good_prompt: pa, bad_prompt: pb, top_candidates: 4 });
    const scanRes = await api("POST", "/scan", { prompt_a: pa, prompt_b: pb, top_k: 24, lens_top_k: 4 });
    state.neurons = scanRes.neurons;
    state.lens = scanRes.lens;
    state.status = await api("GET", "/status");
    const traj = state.lens?.trajectory;
    const topWord = cleanTokenStr(traj?.[traj.length - 1]?.top?.[0]?.token || "");
    if (!state.status?.patched && topWord) {
      state.baselinePrompt = pa;
      state.baselineTopWord = topWord;
    } else if (pa !== state.baselinePrompt) {
      state.baselinePrompt = "";
      state.baselineTopWord = "";
    }
    await bumpSyncVer();
    rebuild3DOrb();
    const top = state.cartograph.causal_ranking?.[0];
    const layerObj = top ? (state.neurons.layers || []).find((x) => x.layer === top.layer) : null;
    const param = top && layerObj
      ? (top.component === "mlp" ? layerObj.mlp_param : top.component === "pli" ? layerObj.pli_param : layerObj.mixer_param)
      : null;

    if (top && param) {
      const targetTok = cleanTokenStr(state.cartograph.target_token);
      state.selectedList = [{
        key: `sub:${top.layer}:${top.component}`,
        layer: top.layer,
        neuronIdx: null,
        param,
        isCausal: true,
        isSublayer: true,
        label: `Key Layer ${top.layer} (${top.component === "mlp" ? "Memory" : top.component === "pli" ? "Input Gate" : "Attention"})`,
      }];
      refreshSelectionUI();
      focusCameraOnLayer(top.layer);
      setGuide(`Layer ${top.layer} drives ${Math.round(top.recovery_pct ?? 0)}% of "${targetTok}" (crimson ring). Use ERASE CONCEPT or TURN OFF.`, true);
    } else {
      clearSelection();
      setGuide(`No single layer dominated — press GRAB CIRCUIT or ${modLabel()}+click bright ◆ to edit a cluster.`);
    }
    updateHUD();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

async function runEraseConcept() {
  if (state.conceptMode) return runSteerConcept(-1);
  if (state.busy) return;
  const pa = els.promptA.value.trim();
  if (!pa) return;
  const pb = (state.isolateMode && els.promptB.value.trim()) ? els.promptB.value.trim() : buildAutoContrastPrompt(pa);
  els.promptB.value = pb;
  const matchingCartoLayer = state.cartograph?.good_prompt === pa ? state.cartograph.causal_ranking?.[0]?.layer : null;
  const preferredLayer = state.selectedList[0]?.layer ?? matchingCartoLayer ?? null;
  setBusy("方向切除中", "Erasing concept direction across top 3 causal layers...");
  try {
    const res = await api("POST", "/erase_concept", {
      good_prompt: pa,
      bad_prompt: pb,
      layer_idx: preferredLayer,
      strength: 1.5,
      num_layers: 3,
    });
    state.cartograph = null;
    state.editedStack.push([]);
    syncEditedSet();
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    await bumpSyncVer();
    const layersStr = (res.layers || [res.layer]).map((l) => `L${l}`).join(", ");
    setGuide(`Erased direction across ${layersStr}. Open CHAT to test, or hit UNDO.`, true);
    await runScan(true, true);
    focusCameraOnLayer(res.layer);
    if (!els.historyPopover.hidden) await loadHistoryPopover();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

async function applyStrength(op, factor) {
  if (state.busy || state.selectedList.length === 0) return;
  const list = state.selectedList;
  const pct = Math.round(factor * 100);
  const conceptTag = state.conceptMode && state.conceptMap ? state.conceptMap.concept : null;
  setBusy("調整中", `Setting ${list.length} target(s) to ${pct}% of original...`);
  try {
    let res;
    if (list.length === 1) {
      const sel = list[0];
      res = await api("POST", "/patch", {
        op,
        param: sel.param,
        factor,
        cols: sel.isSublayer ? null : [sel.neuronIdx],
        layer_idx: sel.layer,
        label: `${sel.label} @ ${pct}%`,
      });
    } else {
      const items = list.map((sel) => ({
        op,
        param: sel.param,
        factor,
        cols: sel.isSublayer ? null : [sel.neuronIdx],
        layer_idx: sel.layer,
      }));
      const lbl = conceptTag ? `${list.length}× "${conceptTag}" @ ${pct}%` : `${list.length} spots @ ${pct}%`;
      res = await api("POST", "/patch_batch", { items, label: lbl, concept: conceptTag });
    }
    if (res?.noop) {
      setGuide(`Already at ${pct}% of original — move the slider to another level${state.conceptMode ? ", or hit ERASE" : ""}.`);
      updateHUD();
      return;
    }
    state.editedStack.push(list.filter((s) => !s.isSublayer).map((s) => s.key));
    state.cartograph = null;
    syncEditedSet();
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    await bumpSyncVer();
    const prevTop = state.baselineTopWord;
    if (state.conceptMode) {
      rebuild3DOrb();
      setGuide(`Set ${list.length} spots to ${pct}% of original. Open CHAT to test, or hit ERASE.`, true);
      updateHUD();
    } else {
      await runScan(true, true);
      const curTop = cleanTokenStr(state.lens?.trajectory?.[state.lens.trajectory.length - 1]?.top?.[0]?.token || "");
      if (prevTop && curTop !== prevTop) {
        setGuide(`Surgery shifted answer: "${prevTop}" -> "${curTop}".`, true);
      } else {
        setGuide(`Set ${list.length} spots to ${pct}% of original.`, true);
      }
      updateHUD();
    }
    if (!els.historyPopover.hidden) await loadHistoryPopover();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

// ==================== PERSISTENT PER-MODEL HISTORY & CHECKPOINT ROLLBACK ====================

async function revertToCheckpoint(step) {
  if (state.busy) return;
  setBusy("復元中", step === 0 ? "Reverting to clean baseline (00)..." : `Reverting to checkpoint ${String(step).padStart(2, "0")}...`);
  try {
    await api("POST", `/undo_to/${step}`);
    state.cartograph = null;
    state.editedStack = state.editedStack.slice(0, step);
    syncEditedSet();
    if (step === 0 && state.neurons?.layers) {
      for (const L of state.neurons.layers) L.edited = false;
    }
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    await bumpSyncVer();
    setGuide(step === 0 ? "Reverted to clean original weights." : `Rolled back to checkpoint ${String(step).padStart(2, "0")}.`, true);
    rebuild3DOrb();
    updateHUD();
    await loadHistoryPopover();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

async function loadHistoryPopover() {
  try {
    const data = await api("GET", "/history");
    els.histModelLabel.textContent = data.model_name ? `HISTORY · ${data.model_name}` : "HISTORY";
    els.histBody.textContent = "";

    const active = data.active || [];
    const saved = data.saved || [];

    const secAct = document.createElement("div");
    secAct.className = "hist-section-label";
    secAct.textContent = `ACTIVE CHECKPOINTS (${active.length})`;
    els.histBody.appendChild(secAct);

    if (active.length === 0) {
      const emptyA = document.createElement("div");
      emptyA.className = "hist-meta";
      emptyA.textContent = "Clean unmodified weights (00 · Baseline).";
      els.histBody.appendChild(emptyA);
    } else {
      for (const a of active.slice().reverse()) {
        const row = document.createElement("div");
        row.className = "hist-row";
        const info = document.createElement("div");
        info.className = "hist-info";
        const t = document.createElement("div");
        t.className = "hist-title crimson";
        t.textContent = `${String(a.step).padStart(2, "0")} · ${a.label}`;
        info.appendChild(t);
        row.appendChild(info);

        if (a.step < active.length) {
          const acts = document.createElement("div");
          acts.className = "hist-acts";
          const btnRev = document.createElement("button");
          btnRev.type = "button";
          btnRev.className = "cmd-btn mini-btn";
          btnRev.textContent = "REVERT HERE";
          btnRev.addEventListener("click", () => revertToCheckpoint(a.step));
          acts.appendChild(btnRev);
          row.appendChild(acts);
        } else {
          const tag = document.createElement("span");
          tag.className = "hist-meta";
          tag.textContent = "CURRENT";
          row.appendChild(tag);
        }
        els.histBody.appendChild(row);
      }

      // Baseline checkpoint 00 row
      const baseRow = document.createElement("div");
      baseRow.className = "hist-row";
      const baseInfo = document.createElement("div");
      baseInfo.className = "hist-info";
      const baseT = document.createElement("div");
      baseT.className = "hist-title";
      baseT.textContent = "00 · Clean Baseline";
      baseInfo.appendChild(baseT);
      const baseActs = document.createElement("div");
      baseActs.className = "hist-acts";
      const btnBase = document.createElement("button");
      btnBase.type = "button";
      btnBase.className = "cmd-btn mini-btn";
      btnBase.textContent = "REVERT HERE";
      btnBase.addEventListener("click", () => revertToCheckpoint(0));
      baseActs.appendChild(btnBase);
      baseRow.append(baseInfo, baseActs);
      els.histBody.appendChild(baseRow);
    }

    const secSaved = document.createElement("div");
    secSaved.className = "hist-section-label";
    secSaved.textContent = `SAVED ACROSS SESSIONS (${saved.length})`;
    els.histBody.appendChild(secSaved);

    if (saved.length === 0) {
      const emptyS = document.createElement("div");
      emptyS.className = "hist-meta";
      emptyS.textContent = "No saved edits for this model yet.";
      els.histBody.appendChild(emptyS);
    } else {
      for (const item of saved) {
        const row = document.createElement("div");
        row.className = "hist-row";
        const info = document.createElement("div");
        info.className = "hist-info";
        const title = document.createElement("div");
        title.className = "hist-title";
        title.textContent = item.label;
        const meta = document.createElement("div");
        meta.className = "hist-meta";
        const klStr = typeof item.mean_kl === "number" ? ` · KL ${item.mean_kl.toFixed(3)}` : "";
        meta.textContent = `${formatTimeAgo(item.timestamp)}${item.summary ? ` · ${item.summary}` : ""}${klStr}`;
        info.append(title, meta);

        const acts = document.createElement("div");
        acts.className = "hist-acts";
        if (item.patch_path || item.replay) {
          const btnRestore = document.createElement("button");
          btnRestore.type = "button";
          btnRestore.className = "cmd-btn mini-btn";
          btnRestore.title = "Reset baseline first, then restore this edit cleanly";
          btnRestore.textContent = "RESTORE";
          btnRestore.addEventListener("click", () => replayHistoryEntry(item.id, item.label, true));
          acts.appendChild(btnRestore);

          const btnRe = document.createElement("button");
          btnRe.type = "button";
          btnRe.className = "cmd-btn mini-btn";
          btnRe.title = "Stack this edit on top of current weights";
          btnRe.textContent = "APPLY";
          btnRe.addEventListener("click", () => replayHistoryEntry(item.id, item.label, false));
          acts.appendChild(btnRe);
        }
        const btnDel = document.createElement("button");
        btnDel.type = "button";
        btnDel.className = "cmd-btn mini-btn";
        btnDel.textContent = "✕";
        btnDel.addEventListener("click", async () => {
          try {
            await api("DELETE", `/history/${encodeURIComponent(item.id)}`);
            await loadHistoryPopover();
          } catch {}
        });
        acts.appendChild(btnDel);
        row.append(info, acts);
        els.histBody.appendChild(row);
      }
    }
  } catch (e) {
    els.histBody.textContent = `Failed to load history: ${e.message}`;
  }
}

async function replayHistoryEntry(entryId, label, clean = false) {
  if (state.busy) return;
  setBusy("復元中", `${clean ? "Restoring clean" : "Applying"} "${label}"...`);
  try {
    const res = await api("POST", `/history/replay/${encodeURIComponent(entryId)}${clean ? "?clean=true" : ""}`);
    if (clean) state.editedStack = [];
    const noOp = res?.detail?.mode === "noop" || (typeof res?.detail?.applied_weights === "number" && res.detail.applied_weights === 0);
    if (!noOp) {
      state.editedStack.push([]);
    }
    syncEditedSet();
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    await bumpSyncVer();
    setGuide(`${clean ? "Cleanly restored" : "Applied"} "${label}" from history.`, true);
    updateHUD();
    rebuild3DOrb();
    await loadHistoryPopover();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
}

function toggleHistoryPopover(forceOpen) {
  const next = typeof forceOpen === "boolean" ? forceOpen : els.historyPopover.hidden;
  els.historyPopover.hidden = !next;
  els.btnHistoryToggle.setAttribute("aria-expanded", String(next));
  if (next) loadHistoryPopover();
}

// ==================== LIVE CO-PILOT SYNC & ADAPTIVE PROGRESS ====================

async function pollSync(force = false) {
  if (state.syncInFlight) return;
  state.syncInFlight = true;
  const startEpoch = state.opEpoch;
  try {
    const data = await api("GET", "/sync");
    const staleBusy = startEpoch !== state.opEpoch && !state.busy;
    if (data.status && !staleBusy) {
      updateProgressBar(data.status);
      if (!data.status.busy && !state.busy && !data.status.progress?.active) {
        els.syncBadge.textContent = `LIVE v${data.version}`;
      }
    }
    if (data.status && !staleBusy && (!state.busy || force)) {
      state.status = data.status;
      updateHUD();
    }
    if (data.version > state.syncVersion && (!state.busy || force)) {
      const full = await api("GET", "/sync?snapshot=1");
      if ((!force && state.busy) || full.version <= state.syncVersion) return;
      state.syncVersion = full.version;
      const prevModel = state.loadedModelName;
      state.status = full.status;
      const newModel = full.status?.model_name || null;
      if (newModel !== prevModel) {
        state.loadedModelName = newModel;
        state.neurons = null;
        state.lens = null;
        state.editedStack = [];
        syncEditedSet();
        state.baselinePrompt = "";
        state.baselineTopWord = "";
        state.conceptMap = null;
        state.chatNonce += 1;
        state.patientThreadId = null;
        state.patientMessages = [];
        clearSelection();
        await refreshModelsAndStatus();
        await loadChatScope(true);
        renderChatLog();
      }
      const c = full.cache || {};
      if (c.neurons) state.neurons = c.neurons;
      if (c.lens) state.lens = c.lens;
      if (c.cartograph !== undefined) state.cartograph = c.cartograph;
      if (c.kl !== undefined && c.kl !== null) state.kl = c.kl;
      if ((full.status?.undo_depth || 0) === 0) {
        state.editedStack = [];
        syncEditedSet();
        if (state.neurons?.layers) {
          for (const L of state.neurons.layers) L.edited = false;
        }
      }
      rebuild3DOrb();
      updateHUD();
      if (newModel && newModel !== prevModel && !state.neurons && !state.busy) {
        setTimeout(() => runScan(false), 50);
      }
    }
  } catch {
    els.syncBadge.textContent = "OFFLINE";
    els.progressTrack.hidden = true;
  } finally {
    state.syncInFlight = false;
  }
}

// ==================== CHAT DRAWER (THREADS, SYSTEM PROMPT, TEMP, CO-PILOT) ====================

function currentChatScope() {
  return state.chatMode === "copilot" ? "__copilot__" : (state.loadedModelName || "default");
}

function activeChatArray() {
  return state.chatMode === "copilot" ? state.copilotMessages : state.patientMessages;
}

function setActiveChatArray(arr) {
  if (state.chatMode === "copilot") state.copilotMessages = arr;
  else state.patientMessages = arr;
}

function getActiveThreadId() {
  return state.chatMode === "copilot" ? state.copilotThreadId : state.patientThreadId;
}

function setActiveThreadId(tid) {
  if (state.chatMode === "copilot") state.copilotThreadId = tid;
  else state.patientThreadId = tid;
}

async function loadChatScope(loadLatestIfEmpty = false) {
  try {
    const sc = currentChatScope();
    const data = await api("GET", `/chats?scope=${encodeURIComponent(sc)}`);
    state.savedThreads = Array.isArray(data.threads) ? data.threads : [];
    if (state.chatMode === "patient") {
      state.systemPrompt = data.system_prompt || "";
      els.chatSysPrompt.value = state.systemPrompt;
      els.chatSysSaved.textContent = state.systemPrompt ? "ACTIVE" : "";
    }
    if (loadLatestIfEmpty && state.savedThreads.length > 0 && activeChatArray().length === 0) {
      const latest = state.savedThreads[0];
      setActiveThreadId(latest.id);
      setActiveChatArray(Array.isArray(latest.messages) ? latest.messages.slice() : []);
    }
    renderThreadsList();
  } catch {
    state.savedThreads = [];
    renderThreadsList();
  }
}

async function persistActiveThread(scopeOverride = null, modeOverride = null) {
  const mode = modeOverride || state.chatMode;
  const scope = scopeOverride || (mode === "copilot" ? "__copilot__" : (state.loadedModelName || "default"));
  const arr = mode === "copilot" ? state.copilotMessages : state.patientMessages;
  const msgs = arr.filter((m) => !m.isError);
  if (msgs.length === 0) return;
  try {
    const tid = mode === "copilot" ? state.copilotThreadId : state.patientThreadId;
    const saved = await api("POST", "/chats/save", {
      scope,
      thread_id: tid,
      messages: msgs,
    });
    if (saved && saved.id) {
      if (mode === "copilot") state.copilotThreadId = saved.id;
      else state.patientThreadId = saved.id;
    }
    if (mode === state.chatMode && scope === currentChatScope()) {
      await loadChatScope(false);
    }
  } catch {}
}

function renderThreadsList() {
  els.chatThreadsList.textContent = "";
  const list = state.savedThreads || [];
  els.chatThreadsCount.textContent = String(list.length);
  if (list.length === 0) {
    const empty = document.createElement("div");
    empty.className = "hist-meta";
    empty.textContent = "No saved chats yet. Messages auto-save here.";
    els.chatThreadsList.appendChild(empty);
    return;
  }
  const activeId = getActiveThreadId();
  for (const th of list) {
    const row = document.createElement("div");
    row.className = `chat-thread-row${th.id === activeId ? " is-active" : ""}`;
    const info = document.createElement("div");
    info.className = "chat-thread-info";
    const title = document.createElement("div");
    title.className = "chat-thread-title";
    title.textContent = th.title || "Chat";
    const meta = document.createElement("div");
    meta.className = "chat-thread-meta";
    const count = Array.isArray(th.messages) ? th.messages.length : 0;
    meta.textContent = `${count} msg${count === 1 ? "" : "s"} · ${formatTimeAgo(th.updated_at)}`;
    info.append(title, meta);
    info.addEventListener("click", () => {
      if (state.busy) return;
      state.chatNonce += 1;
      setActiveThreadId(th.id);
      setActiveChatArray(Array.isArray(th.messages) ? th.messages.slice() : []);
      renderThreadsList();
      renderChatLog();
      els.chatThreadsPane.hidden = true;
      els.btnChatThreads.classList.remove("is-on");
      els.btnChatThreads.setAttribute("aria-expanded", "false");
    });

    const btnDel = document.createElement("button");
    btnDel.type = "button";
    btnDel.className = "cmd-btn mini-btn";
    btnDel.textContent = "✕";
    btnDel.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (state.busy) return;
      try {
        await api("DELETE", `/chats/${encodeURIComponent(th.id)}?scope=${encodeURIComponent(currentChatScope())}`);
        if (getActiveThreadId() === th.id) {
          state.chatNonce += 1;
          setActiveThreadId(null);
          setActiveChatArray([]);
          renderChatLog();
        }
        await loadChatScope(false);
      } catch {}
    });
    row.append(info, btnDel);
    els.chatThreadsList.appendChild(row);
  }
}

function renderChatLog() {
  els.chatLog.textContent = "";
  const msgs = activeChatArray();
  if (msgs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "chat-empty muted";
    empty.textContent = state.chatMode === "copilot"
      ? "Ask Co-Pilot to map concepts, inspect layers/SVD, run surgery, or evaluate the local model using Code Mode."
      : "Talk to the local model before and after editing its weights. Open SYS above to set a system prompt or temperature.";
    els.chatLog.appendChild(empty);
    return;
  }
  for (const m of msgs) {
    const row = document.createElement("div");
    row.className = `chat-msg ${m.role === "user" ? "is-user" : "is-ai"}${m.patched ? " is-edited" : ""}`;
    const meta = document.createElement("div");
    meta.className = "chat-meta";
    if (m.role === "user") {
      meta.textContent = "YOU";
    } else if (state.chatMode === "copilot") {
      meta.textContent = `CO-PILOT${m.elapsed != null ? ` · ${m.elapsed}s` : ""}`;
    } else {
      const tag = m.patched ? " [EDITED BRAIN]" : " [ORIGINAL]";
      meta.textContent = `AI${tag}${m.elapsed != null ? ` · ${m.elapsed}s` : ""}`;
      if (m.patched) meta.classList.add("crimson");
    }
    row.appendChild(meta);

    if (Array.isArray(m.steps) && m.steps.length > 0) {
      const stepsBox = document.createElement("div");
      stepsBox.className = "chat-steps";
      for (const s of m.steps) {
        const pill = document.createElement("div");
        pill.className = "chat-step-pill";
        pill.textContent = `${s.tool} [${s.ok ? "ok" : "err"}]`;
        stepsBox.appendChild(pill);
      }
      row.appendChild(stepsBox);
    }

    const body = document.createElement("div");
    body.className = "chat-text";
    body.textContent = m.content;
    row.appendChild(body);
    els.chatLog.appendChild(row);
  }
  els.chatLog.scrollTop = els.chatLog.scrollHeight;
}

function toggleChatDrawer(forceOpen) {
  const next = typeof forceOpen === "boolean" ? forceOpen : els.chatDrawer.hidden;
  els.chatDrawer.hidden = !next;
  els.btnChatToggle.classList.toggle("is-open", next);
  els.btnChatToggle.setAttribute("aria-expanded", String(next));
  els.btnChatToggle.textContent = next ? "CLOSE CHAT" : "CHAT";
  if (next) {
    loadChatScope(false);
    renderChatLog();
    els.chatInput.focus();
  }
}

async function setChatMode(mode) {
  if (state.busy) return;
  if (mode === "copilot" && !state.copilotVerified) return;
  state.chatMode = mode;
  syncCopilotVisibility();
  await loadChatScope(true);
  renderChatLog();
  els.chatInput.focus();
}

async function sendChatMessage() {
  if (state.busy) return;
  const text = els.chatInput.value.trim();
  if (!text) return;
  els.chatInput.value = "";
  const nonce = state.chatNonce;
  const mode = state.chatMode;
  const targetScope = mode === "copilot" ? "__copilot__" : (state.loadedModelName || "default");
  const list = mode === "copilot" ? state.copilotMessages : state.patientMessages;
  const userEntry = { role: "user", content: text, isError: false };
  list.push(userEntry);
  renderChatLog();

  setBusy("応答中", mode === "copilot" ? "Co-Pilot is inspecting & running Code Mode..." : "Model is replying...");
  try {
    if (mode === "copilot") {
      const payload = list
        .filter((m) => !m.isError)
        .map((m) => ({ role: m.role, content: m.content }));
      const res = await api("POST", "/copilot/chat", { messages: payload, max_rounds: 6 });
      if (nonce !== state.chatNonce) return;
      list.push({
        role: "assistant",
        content: res.reply,
        steps: res.steps || [],
        elapsed: res.elapsed_s,
        isError: false,
      });
      state.status = await api("GET", "/status");
      if (state.status?.loaded) state.kl = await api("GET", "/kl");
      await pollSync(true);
      updateHUD();
      if (!els.historyPopover.hidden) await loadHistoryPopover();
    } else {
      const payload = [];
      if (state.systemPrompt.trim()) {
        payload.push({ role: "system", content: state.systemPrompt.trim() });
      }
      for (const m of list) {
        if (!m.isError && !m.isEmpty && !(m.role === "assistant" && m.content === "(empty reply)")) {
          payload.push({ role: m.role, content: m.content });
        }
      }
      const res = await api("POST", "/chat", {
        messages: payload,
        max_new_tokens: 64,
        temperature: state.chatTemp,
        seed: state.chatTemp > 0 ? Math.floor(Math.random() * 100000) : 42,
      });
      if (nonce !== state.chatNonce) return;
      list.push({
        role: "assistant",
        content: res.reply,
        patched: Boolean(res.patched),
        elapsed: res.elapsed_s,
        isError: false,
        isEmpty: Boolean(res.is_empty || res.reply === "(empty reply)"),
      });
    }
    renderChatLog();
    await persistActiveThread(targetScope, mode);
  } catch (e) {
    if (nonce !== state.chatNonce) return;
    userEntry.isError = true;
    list.push({ role: "assistant", content: `[ERR] ${e.message}`, patched: false, isError: true });
    renderChatLog();
  } finally {
    setBusy(null);
  }
}

let _sysSaveTimer = null;
function scheduleSaveSystemPrompt() {
  const targetScope = state.loadedModelName || "default";
  const promptVal = els.chatSysPrompt.value;
  state.systemPrompt = promptVal;
  els.chatSysSaved.textContent = "SAVING...";
  if (_sysSaveTimer) clearTimeout(_sysSaveTimer);
  _sysSaveTimer = setTimeout(async () => {
    try {
      await api("POST", "/chats/system_prompt", {
        scope: targetScope,
        system_prompt: promptVal,
      });
      if ((state.loadedModelName || "default") === targetScope) {
        els.chatSysSaved.textContent = promptVal.trim() ? "SAVED" : "CLEARED";
      }
    } catch {
      if ((state.loadedModelName || "default") === targetScope) {
        els.chatSysSaved.textContent = "ERR";
      }
    }
  }, 450);
}

// ==================== EXPORT / IMPORT DIALOG ====================

function switchExportTab(tabName) {
  for (const btn of document.querySelectorAll(".export-tab")) {
    const active = btn.dataset.etab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  $("etab-patch").hidden = tabName !== "patch";
  $("etab-model").hidden = tabName !== "model";
}

async function refreshSavedPatchesList() {
  els.savedPatchesList.textContent = "";
  try {
    const patches = await api("GET", "/patches");
    if (!patches.length) {
      const empty = document.createElement("div");
      empty.className = "hist-meta";
      empty.textContent = "No .wsp.pt patches saved yet.";
      els.savedPatchesList.appendChild(empty);
      return;
    }
    for (const p of patches.slice(0, 12)) {
      const row = document.createElement("div");
      row.className = "dir-row";
      const lbl = document.createElement("span");
      lbl.textContent = `${p.name} · ${p.size_kb} KB`;
      const acts = document.createElement("div");
      acts.className = "hist-acts";

      const btnLoad = document.createElement("button");
      btnLoad.type = "button";
      btnLoad.className = "cmd-btn mini-btn";
      btnLoad.textContent = "APPLY";
      btnLoad.addEventListener("click", async () => {
        if (state.busy) return;
        els.patchImportStatus.textContent = `Applying ${p.name}...`;
        setBusy("読込中", `Applying ${p.name}...`);
        try {
          const res = await api("POST", "/load_patch", { path: p.path, scale: 1.0 });
          state.editedStack.push([]);
          syncEditedSet();
          state.status = await api("GET", "/status");
          state.kl = await api("GET", "/kl");
          await bumpSyncVer();
          els.patchImportStatus.textContent = `Applied ${p.name} (${res.applied_weights.toLocaleString()} weights).`;
          setGuide(`Applied patch ${p.name}.`, true);
          updateHUD();
          rebuild3DOrb();
          if (!els.historyPopover.hidden) await loadHistoryPopover();
        } catch (e) {
          els.patchImportStatus.textContent = `Error: ${e.message}`;
        } finally {
          setBusy(null);
        }
      });

      const aDl = document.createElement("a");
      aDl.className = "cmd-btn mini-btn";
      aDl.href = `/patches/download/${encodeURIComponent(p.name)}`;
      aDl.download = p.name;
      aDl.textContent = "DL";

      acts.append(btnLoad, aDl);
      row.append(lbl, acts);
      els.savedPatchesList.appendChild(row);
    }
  } catch (e) {
    els.savedPatchesList.textContent = `Error loading patches: ${e.message}`;
  }
}

async function openExportDialog() {
  if (state.busy || !state.status?.loaded) return;
  switchExportTab("patch");
  const hasEdits = (state.status?.undo_depth || 0) > 0;
  els.saveName.value = `${state.loadedModelName || "model"}_patch_${Date.now().toString().slice(-4)}`;
  els.btnSavePatchSubmit.disabled = !hasEdits;
  els.patchSaveResult.hidden = true;
  els.patchImportStatus.textContent = hasEdits ? "" : "No active edits yet — you can still import a .wsp.pt patch or export a model copy.";
  els.exportModelName.value = `${state.loadedModelName || "model"}-edited`;
  els.exportModelStatus.textContent = "";
  els.saveDialog.showModal();
  await refreshSavedPatchesList();
}

// ==================== SETTINGS MODAL (MODELS / HARDWARE / KEYBINDS / API / MCP) ====================

function switchSettingsTab(tabName) {
  state.recordingKey = null;
  for (const btn of document.querySelectorAll(".modal-tab")) {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const t of ["models", "hardware", "keybinds", "api", "mcp"]) {
    $(`tab-${t}`).hidden = tabName !== t;
  }
}

function renderHardwareTab(hw) {
  if (!hw) return;
  state.hardwareInfo = hw;
  const parts = [`CPU: ${hw.cpu_count} threads (active: ${hw.active_cpu_threads})`];
  if (hw.cuda_available) parts.push(`CUDA GPUs: ${(hw.devices || []).filter((d) => d.id.startsWith("cuda")).length}`);
  if (hw.mps_available) parts.push("Apple MPS");
  if (hw.xpu_available) parts.push("Intel XPU");
  parts.push(`Current: ${hw.active_device || "none"} (${hw.active_dtype || "-"})`);
  els.hwDetectedSummary.textContent = parts.join(" · ");

  els.hwDevice.textContent = "";
  for (const d of (hw.devices || [])) {
    const opt = document.createElement("option");
    opt.value = d.id;
    opt.textContent = d.label;
    els.hwDevice.appendChild(opt);
  }
  const conf = hw.configured || {};
  els.hwDevice.value = conf.device || "auto";
  els.hwDtype.value = conf.dtype || "bfloat16";
  els.hwThreads.max = String(hw.cpu_count || 64);
  els.hwThreads.value = String(conf.cpu_threads || Math.min(6, hw.cpu_count || 6));
  els.hwStatus.textContent = "";
}

function renderKeybindsTab() {
  els.kbMultiMod.value = state.draftKeybinds.multi_select_mod || "shift";
  els.kbList.textContent = "";
  for (const [key, label] of KEYBIND_LABELS) {
    const row = document.createElement("div");
    row.className = "kb-row";
    const span = document.createElement("span");
    span.textContent = label;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `cmd-btn mini-btn kb-btn${state.recordingKey === key ? " is-recording" : ""}`;
    btn.textContent = state.recordingKey === key ? "PRESS KEY..." : (state.draftKeybinds[key] || "");
    btn.addEventListener("click", () => {
      state.recordingKey = state.recordingKey === key ? null : key;
      renderKeybindsTab();
    });
    row.append(span, btn);
    els.kbList.appendChild(row);
  }
}

function formatKeyCombo(ev) {
  const k = (ev.key || "").toLowerCase();
  if (["control", "shift", "alt", "meta"].includes(k)) return null;
  const parts = [];
  if (ev.ctrlKey || ev.metaKey) parts.push("ctrl");
  if (ev.altKey) parts.push("alt");
  const isLetter = /^[a-z]$/.test(k);
  if (ev.shiftKey && (k.length > 1 || isLetter || ev.ctrlKey || ev.metaKey || ev.altKey)) {
    parts.push("shift");
  }
  parts.push(k === " " ? "space" : k);
  return parts.join("+");
}

function renderSettingsConfig(cfg) {
  state.config = cfg;
  state.copilotVerified = Boolean(cfg?.api?.verified);
  if (cfg?.keybinds) {
    state.keybinds = { ...DEFAULT_KEYBINDS, ...cfg.keybinds };
    state.draftKeybinds = { ...state.keybinds };
  }
  syncCopilotVisibility();
  refreshSelectionUI();
  if (!state.busy && !state.hovered) {
    els.hudHover.textContent = defaultHoverHint();
  }

  // Local model dirs
  els.cfgDirsList.textContent = "";
  const activeRoots = cfg?.active_roots || [];
  const customSet = new Set((cfg?.model_dirs || []).map((d) => d.toLowerCase()));
  for (const root of activeRoots) {
    const row = document.createElement("div");
    row.className = "dir-row";
    const span = document.createElement("span");
    span.textContent = root;
    row.appendChild(span);
    if (customSet.has(root.toLowerCase())) {
      const btnRem = document.createElement("button");
      btnRem.type = "button";
      btnRem.className = "cmd-btn mini-btn";
      btnRem.textContent = "REMOVE";
      btnRem.addEventListener("click", async () => {
        try {
          const next = await api("POST", "/config/model_dir/remove", { path: root });
          renderSettingsConfig(next);
          await refreshModelsAndStatus();
        } catch {}
      });
      row.appendChild(btnRem);
    } else {
      const tag = document.createElement("span");
      tag.className = "muted";
      tag.textContent = "DEFAULT";
      row.appendChild(tag);
    }
    els.cfgDirsList.appendChild(row);
  }

  els.hfTokenInput.placeholder = cfg?.has_hf_token
    ? `Saved token (${cfg.hf_token_hint}) — enter new value to replace`
    : "Optional HF_TOKEN (for gated models like Gemma / Llama)";

  // API fields
  const a = cfg?.api || {};
  els.apiProvider.value = a.provider || "openai_compat";
  els.apiBaseUrl.value = a.base_url || "";
  els.apiModel.value = a.model || "";
  els.apiKey.value = "";
  els.apiKey.placeholder = a.has_api_key
    ? `Saved key (${a.api_key_hint}) — leave blank to keep`
    : "API key (optional for local Ollama / LM Studio)";
  els.apiVerifyStatus.textContent = a.verified ? `VERIFIED · ${a.model}` : "NOT VERIFIED (CO-PILOT HIDDEN)";
  els.apiVerifyStatus.className = a.verified ? "bright" : "muted";
}

async function openSettings(tab = "models") {
  switchSettingsTab(tab);
  if (!els.settingsDialog.open) els.settingsDialog.showModal();
  try {
    const [cfg, mcp, hw] = await Promise.all([api("GET", "/config"), api("GET", "/mcp/info"), api("GET", "/hardware")]);
    renderSettingsConfig(cfg);
    renderHardwareTab(hw);
    renderKeybindsTab();
    state.mcpInfo = mcp;
    els.mcpJsonBox.textContent = JSON.stringify(mcp.config_snippet, null, 2);
    els.mcpSkillPath.textContent = mcp.skill_path;
  } catch (e) {
    els.hfStatus.textContent = `Error: ${e.message}`;
  }
}

// ==================== GLOBAL KEYBINDS ====================

document.addEventListener("keydown", (ev) => {
  if (state.recordingKey && els.settingsDialog.open) {
    ev.preventDefault();
    if (ev.key === "Escape") {
      state.recordingKey = null;
      renderKeybindsTab();
      return;
    }
    const combo = formatKeyCombo(ev);
    if (combo) {
      for (const [k, v] of Object.entries(state.draftKeybinds)) {
        if (k !== "multi_select_mod" && k !== state.recordingKey && v === combo) {
          els.kbStatus.textContent = `"${combo.toUpperCase()}" is already assigned to another action — pick a unique key.`;
          return;
        }
      }
      state.draftKeybinds[state.recordingKey] = combo;
      state.recordingKey = null;
      renderKeybindsTab();
      els.kbStatus.textContent = "Unsaved changes — click SAVE KEYBINDS.";
    }
    return;
  }

  if (els.settingsDialog.open || els.saveDialog.open) return;
  const tag = (ev.target?.tagName || "").toUpperCase();
  const inType = tag === "INPUT" ? (ev.target.type || "text").toLowerCase() : "";
  const isTextInput = tag === "TEXTAREA" || tag === "SELECT" || ev.target?.isContentEditable || (tag === "INPUT" && !["range", "checkbox", "radio", "button", "submit"].includes(inType));
  if (isTextInput) return;

  const combo = formatKeyCombo(ev);
  if (!combo) return;
  const kb = state.keybinds;

  if (combo === kb.toggle_chat) {
    ev.preventDefault();
    toggleChatDrawer();
  } else if (combo === kb.toggle_concept) {
    ev.preventDefault();
    if (!state.busy) setConceptMode(!state.conceptMode);
  } else if (combo === kb.grab_circuit) {
    ev.preventDefault();
    grabTopCluster();
  } else if (combo === kb.undo) {
    ev.preventDefault();
    if (!els.btnUndo.disabled) els.btnUndo.click();
  } else if (combo === kb.apply) {
    ev.preventDefault();
    if (!els.btnApply.disabled) els.btnApply.click();
  } else if (combo === kb.focus_prompt) {
    ev.preventDefault();
    els.promptA.focus();
    els.promptA.select();
  } else if (combo === kb.open_settings) {
    ev.preventDefault();
    if (!state.busy) openSettings("hardware");
  }
});

// ==================== WIRE CONTROLS & BOOT ====================

function setConceptMode(on) {
  state.conceptMode = on;
  els.btnModeConcept.classList.toggle("is-on", on);
  els.btnModeConcept.setAttribute("aria-pressed", String(on));
  els.btnRun.textContent = on ? "MAP" : "ASK";
  els.isolateLabel.textContent = on ? "Opposite concept (optional):" : "Subtract shared words:";
  if (on) {
    if (!els.promptA.value.trim() || els.promptA.value.trim() === "The capital of France is") els.promptA.value = "happy";
    if (!els.promptB.value.trim() || els.promptB.value.trim() === "The capital of Japan is") els.promptB.value = "sad";
    els.promptA.placeholder = "Type any concept to map (e.g. happy, pirate, formal)...";
    setGuide('CONCEPT mode: type an idea like "happy" or "pirate" and press MAP.');
  } else {
    if (els.promptA.value.trim() === "happy") els.promptA.value = "The capital of France is";
    if (els.promptB.value.trim() === "sad") els.promptB.value = "The capital of Japan is";
    els.promptA.placeholder = "Type a sentence (or switch to CONCEPT mode)...";
    setGuide("PROMPT mode: type a sentence to inspect what word the model predicts next.");
  }
  updateHUD();
  rebuild3DOrb();
}

els.volSlider.addEventListener("input", syncSliderUI);
els.chatTempSlider.value = state.chatTemp.toFixed(1);
syncTempUI();
els.chatTempSlider.addEventListener("input", syncTempUI);
els.chatSysPrompt.addEventListener("input", scheduleSaveSystemPrompt);

els.btnModeConcept.addEventListener("click", () => setConceptMode(!state.conceptMode));
els.btnRun.addEventListener("click", () => runPrimaryAction());
els.promptA.addEventListener("keydown", (e) => { if (e.key === "Enter") runPrimaryAction(); });
els.promptB.addEventListener("keydown", (e) => { if (e.key === "Enter") runPrimaryAction(); });

els.btnIsolate.addEventListener("click", () => {
  state.isolateMode = !state.isolateMode;
  els.isolateRow.hidden = !state.isolateMode;
  els.btnIsolate.classList.toggle("is-on", state.isolateMode);
  els.btnIsolate.setAttribute("aria-expanded", String(state.isolateMode));
});

els.btnGrabCluster.addEventListener("click", grabTopCluster);
els.btnFindKey.addEventListener("click", runAutoFindKey);
els.btnBoostConcept.addEventListener("click", () => runSteerConcept(+1));
els.btnErase.addEventListener("click", runEraseConcept);
els.btnClearSel.addEventListener("click", clearSelection);
els.btnApply.addEventListener("click", () => applyStrength("set_scale", Number(els.volSlider.value) / 100));
els.btnOff.addEventListener("click", () => {
  els.volSlider.value = "0";
  syncSliderUI();
  applyStrength("set_scale", 0);
});

els.btnHistoryToggle.addEventListener("click", () => toggleHistoryPopover());
els.btnHistClose.addEventListener("click", () => toggleHistoryPopover(false));
els.btnHistClear.addEventListener("click", async () => {
  try {
    await api("POST", "/history/clear");
    await loadHistoryPopover();
  } catch {}
});

els.btnChatToggle.addEventListener("click", () => toggleChatDrawer());
els.btnChatClose.addEventListener("click", () => toggleChatDrawer(false));
els.btnChatPatient.addEventListener("click", () => setChatMode("patient"));
els.btnChatCopilot.addEventListener("click", () => setChatMode("copilot"));

els.btnChatThreads.addEventListener("click", async () => {
  const next = els.chatThreadsPane.hidden;
  els.chatThreadsPane.hidden = !next;
  els.btnChatThreads.classList.toggle("is-on", next);
  els.btnChatThreads.setAttribute("aria-expanded", String(next));
  if (next) {
    els.chatSysPane.hidden = true;
    els.btnChatSys.classList.remove("is-on");
    els.btnChatSys.setAttribute("aria-expanded", "false");
    await loadChatScope(false);
  }
});

els.btnChatSys.addEventListener("click", () => {
  const next = els.chatSysPane.hidden;
  els.chatSysPane.hidden = !next;
  els.btnChatSys.classList.toggle("is-on", next);
  els.btnChatSys.setAttribute("aria-expanded", String(next));
  if (next) {
    els.chatThreadsPane.hidden = true;
    els.btnChatThreads.classList.remove("is-on");
    els.btnChatThreads.setAttribute("aria-expanded", "false");
  }
});

els.btnChatClear.addEventListener("click", async () => {
  if (state.busy) return;
  await persistActiveThread();
  state.chatNonce += 1;
  setActiveThreadId(null);
  setActiveChatArray([]);
  renderThreadsList();
  renderChatLog();
  els.chatInput.focus();
});
els.btnChatSend.addEventListener("click", sendChatMessage);
els.chatInput.addEventListener("keydown", (e) => { if (e.key === "Enter") sendChatMessage(); });

els.btnAddModel.addEventListener("click", () => openSettings("models"));
els.btnSettings.addEventListener("click", () => openSettings("hardware"));
els.settingsClose.addEventListener("click", () => {
  state.recordingKey = null;
  els.settingsDialog.close();
});
els.settingsDialog.addEventListener("cancel", (ev) => {
  if (state.recordingKey) {
    ev.preventDefault();
    state.recordingKey = null;
    renderKeybindsTab();
  }
});
els.settingsDialog.addEventListener("close", () => {
  state.recordingKey = null;
});

for (const btn of document.querySelectorAll(".modal-tab")) {
  btn.addEventListener("click", () => switchSettingsTab(btn.dataset.tab));
}
for (const btn of document.querySelectorAll(".export-tab")) {
  btn.addEventListener("click", () => switchExportTab(btn.dataset.etab));
}
for (const btn of document.querySelectorAll(".hf-preset")) {
  btn.addEventListener("click", () => { els.hfRepoInput.value = btn.dataset.repo; });
}
for (const btn of document.querySelectorAll(".api-preset")) {
  btn.addEventListener("click", () => {
    els.apiProvider.value = btn.dataset.provider;
    els.apiBaseUrl.value = btn.dataset.url;
    els.apiModel.value = btn.dataset.model;
  });
}

// Hardware settings handlers
async function saveHardwareSettings(reloadModel = false) {
  const dev = els.hwDevice.value;
  const dt = els.hwDtype.value;
  const thr = Math.max(1, parseInt(els.hwThreads.value, 10) || 6);
  els.hwStatus.textContent = "Saving hardware config...";
  try {
    const cfg = await api("POST", "/config/hardware", { device: dev, dtype: dt, cpu_threads: thr });
    renderSettingsConfig(cfg);
    if (reloadModel && state.loadedModelName) {
      els.settingsDialog.close();
      setBusy("読込中", `Reloading ${state.loadedModelName} on ${dev} (${dt})...`);
      try {
        state.status = await api("POST", "/load", { model: state.loadedModelName, device: dev, dtype: dt });
        state.neurons = null;
        state.lens = null;
        state.cartograph = null;
        state.conceptMap = null;
        state.kl = null;
        state.editedStack = [];
        syncEditedSet();
        clearSelection();
        await refreshModelsAndStatus();
        await runPrimaryAction(true);
        setGuide(`Reloaded ${state.loadedModelName} on ${state.status?.device || dev} (${dt}).`, true);
      } finally {
        setBusy(null);
      }
    } else {
      const hw = await api("GET", "/hardware");
      renderHardwareTab(hw);
      els.hwStatus.textContent = "Saved. Click APPLY & RELOAD to move the active model.";
    }
  } catch (e) {
    els.hwStatus.textContent = `Error: ${e.message}`;
    els.hudHover.textContent = `Error: ${e.message}`;
    if (reloadModel) await refreshModelsAndStatus().catch(() => {});
  }
}

els.btnHwSave.addEventListener("click", () => saveHardwareSettings(false));
els.btnHwApply.addEventListener("click", () => saveHardwareSettings(true));

// Keybinds settings handlers
els.kbMultiMod.addEventListener("change", () => {
  state.draftKeybinds.multi_select_mod = els.kbMultiMod.value;
  els.kbStatus.textContent = "Unsaved changes — click SAVE KEYBINDS.";
});

els.btnKbSave.addEventListener("click", async () => {
  state.recordingKey = null;
  try {
    const cfg = await api("POST", "/config/keybinds", { keybinds: state.draftKeybinds });
    renderSettingsConfig(cfg);
    renderKeybindsTab();
    els.kbStatus.textContent = "Keybinds saved.";
  } catch (e) {
    els.kbStatus.textContent = `Error: ${e.message}`;
  }
});

els.btnKbReset.addEventListener("click", async () => {
  state.recordingKey = null;
  try {
    const cfg = await api("POST", "/config/keybinds", { reset: true });
    renderSettingsConfig(cfg);
    renderKeybindsTab();
    els.kbStatus.textContent = "Reset to defaults.";
  } catch (e) {
    els.kbStatus.textContent = `Error: ${e.message}`;
  }
});

els.btnAddDir.addEventListener("click", async () => {
  const path = els.cfgModelDir.value.trim();
  if (!path) return;
  els.hfStatus.textContent = "Adding directory...";
  try {
    const cfg = await api("POST", "/config/model_dir", { path });
    els.cfgModelDir.value = "";
    renderSettingsConfig(cfg);
    const models = await refreshModelsAndStatus();
    els.hfStatus.textContent = `Directory added (${models.length} model(s) available).`;
  } catch (e) {
    els.hfStatus.textContent = `Error: ${e.message}`;
  }
});

els.btnHfSaveTok.addEventListener("click", async () => {
  try {
    const cfg = await api("POST", "/config/hf_token", { token: els.hfTokenInput.value.trim() });
    els.hfTokenInput.value = "";
    renderSettingsConfig(cfg);
    els.hfStatus.textContent = cfg.has_saved_hf_token
      ? "HF token saved locally."
      : (cfg.has_env_hf_token ? "Local HF token cleared (using HF_TOKEN from environment)." : "HF token cleared.");
  } catch (e) {
    els.hfStatus.textContent = `Error: ${e.message}`;
  }
});

els.btnHfDownload.addEventListener("click", async () => {
  const repoId = els.hfRepoInput.value.trim();
  if (!repoId) return;
  els.btnHfDownload.disabled = true;
  els.hfStatus.textContent = `Downloading ${repoId} (.safetensors only)...`;
  try {
    const res = await api("POST", "/models/download", {
      repo_id: repoId,
      hf_token: els.hfTokenInput.value.trim() || null,
    });
    els.hfTokenInput.value = "";
    els.hfStatus.textContent = `Downloaded ${res.name} (${res.size_gb} GB) in ${res.elapsed_s}s.`;
    await refreshModelsAndStatus();
  } catch (e) {
    els.hfStatus.textContent = `Download error: ${e.message}`;
  } finally {
    els.btnHfDownload.disabled = false;
  }
});

els.btnApiClearKey.addEventListener("click", async () => {
  try {
    const cfg = await api("POST", "/config/api", { clear_key: true });
    renderSettingsConfig(cfg);
    renderChatLog();
  } catch {}
});

els.btnApiVerify.addEventListener("click", async () => {
  els.btnApiVerify.disabled = true;
  els.apiVerifyStatus.textContent = "VERIFYING LIVE...";
  els.apiVerifyStatus.className = "muted";
  try {
    await api("POST", "/config/api", {
      provider: els.apiProvider.value,
      base_url: els.apiBaseUrl.value.trim(),
      model: els.apiModel.value.trim(),
      api_key: els.apiKey.value.trim() || null,
    });
    const vres = await api("POST", "/copilot/verify");
    renderSettingsConfig(vres.config);
    renderChatLog();
    els.apiVerifyStatus.textContent = `VERIFIED (${vres.verification.latency_ms}ms) — CO-PILOT UNLOCKED`;
    els.apiVerifyStatus.className = "bright";
  } catch (e) {
    els.apiVerifyStatus.textContent = `FAILED: ${e.message}`;
    els.apiVerifyStatus.className = "crimson";
    state.copilotVerified = false;
    syncCopilotVisibility();
    renderChatLog();
  } finally {
    els.btnApiVerify.disabled = false;
  }
});

els.btnCopyMcp.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.mcpJsonBox.textContent);
    els.btnCopyMcp.textContent = "COPIED";
    setTimeout(() => { els.btnCopyMcp.textContent = "COPY JSON"; }, 1400);
  } catch {}
});

els.btnCopySkill.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.mcpSkillPath.textContent);
    els.btnCopySkill.textContent = "COPIED";
    setTimeout(() => { els.btnCopySkill.textContent = "COPY PATH"; }, 1400);
  } catch {}
});

els.btnUndo.addEventListener("click", async () => {
  if (state.busy) return;
  setBusy("取消中", "Undoing last surgery step...");
  try {
    await api("POST", "/undo");
    state.cartograph = null;
    state.editedStack.pop();
    syncEditedSet();
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    if ((state.status?.undo_depth || 0) === 0) {
      state.editedStack = [];
      syncEditedSet();
      if (state.neurons?.layers) {
        for (const L of state.neurons.layers) L.edited = false;
      }
    }
    await bumpSyncVer();
    if (state.conceptMode) {
      setGuide((state.status?.undo_depth || 0) === 0 ? "Undid last edit — back to untouched weights." : "Undid last surgery step.");
      rebuild3DOrb();
      updateHUD();
    } else {
      await runScan(true);
    }
    if (!els.historyPopover.hidden) await loadHistoryPopover();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
});

els.btnReset.addEventListener("click", async () => {
  if (state.busy) return;
  setBusy("初期化中", "Resetting model to clean original weights...");
  try {
    await api("POST", "/revert");
    state.cartograph = null;
    state.editedStack = [];
    syncEditedSet();
    if (state.neurons?.layers) {
      for (const L of state.neurons.layers) L.edited = false;
    }
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    setGuide("Reset complete — model is back to untouched original weights.");
    await bumpSyncVer();
    if (state.conceptMode) {
      rebuild3DOrb();
      updateHUD();
    } else {
      await runScan(true, true);
    }
    if (!els.historyPopover.hidden) await loadHistoryPopover();
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
});

// Export / Import dialog handlers
els.btnSave.addEventListener("click", openExportDialog);
els.saveCancel.addEventListener("click", () => els.saveDialog.close());

els.saveForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (state.busy) return;
  const fname = els.saveName.value.trim();
  if (!fname) return;
  setBusy("保存中", `Saving ${fname}.wsp.pt...`);
  try {
    const res = await api("POST", "/save_patch", { filename: fname, notes: "saved from WEIGHT.LAB" });
    await bumpSyncVer();
    els.patchSaveMsg.textContent = `Saved ${res.filename} (${res.size_kb} KB · ${res.total_changed.toLocaleString()} weights)`;
    els.patchDownloadLink.href = res.download_url;
    els.patchDownloadLink.download = res.filename;
    els.patchSaveResult.hidden = false;
    setGuide(`Saved ${res.size_kb} KB patch (${res.total_changed.toLocaleString()} edited weights).`);
    await refreshSavedPatchesList();
    if (!els.historyPopover.hidden) await loadHistoryPopover();
  } catch (e) {
    els.patchImportStatus.textContent = `Error: ${e.message}`;
  } finally {
    setBusy(null);
  }
});

els.btnImportPatch.addEventListener("click", () => {
  if (state.busy) return;
  els.importPatchFile.value = "";
  els.importPatchFile.click();
});

els.importPatchFile.addEventListener("change", async () => {
  const file = els.importPatchFile.files?.[0];
  if (!file || state.busy) return;
  els.patchImportStatus.textContent = `Importing & applying ${file.name}...`;
  setBusy("読込中", `Importing ${file.name}...`);
  try {
    const buf = await file.arrayBuffer();
    const r = await fetch("/patches/upload?apply=true", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Patch-Name": file.name,
      },
      body: buf,
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    if ((data.detail?.applied_weights || 0) > 0) {
      state.editedStack.push([]);
      syncEditedSet();
    }
    state.status = await api("GET", "/status");
    state.kl = await api("GET", "/kl");
    await bumpSyncVer();
    els.patchImportStatus.textContent = `Imported & applied ${data.name} (${data.detail?.applied_weights?.toLocaleString() || 0} weights).`;
    setGuide(`Imported patch ${data.name}.`, true);
    updateHUD();
    rebuild3DOrb();
    await refreshSavedPatchesList();
    if (!els.historyPopover.hidden) await loadHistoryPopover();
  } catch (e) {
    els.patchImportStatus.textContent = `Import error: ${e.message}`;
  } finally {
    setBusy(null);
  }
});

els.btnExportModel.addEventListener("click", async () => {
  if (state.busy) return;
  const outName = els.exportModelName.value.trim();
  if (!outName) return;
  els.btnExportModel.disabled = true;
  els.exportModelStatus.textContent = `Exporting standalone .safetensors copy "${outName}"...`;
  setBusy("出力中", `Exporting full model copy "${outName}"...`);
  try {
    const res = await api("POST", "/export_model", { name: outName });
    els.exportModelStatus.textContent = `Exported ${res.name} (${res.size_gb} GB) to ${res.path} in ${res.elapsed_s}s.`;
    setGuide(`Exported standalone modified model "${res.name}" (${res.size_gb} GB).`, true);
    await refreshModelsAndStatus();
  } catch (e) {
    els.exportModelStatus.textContent = `Export error: ${e.message}`;
  } finally {
    els.btnExportModel.disabled = false;
    setBusy(null);
  }
});

els.modelSelect.addEventListener("change", async () => {
  if (state.busy) return;
  const target = els.modelSelect.value;
  if (!target) return;
  setBusy("読込中", `Loading ${target}...`);
  try {
    state.status = await api("POST", "/load", { model: target });
    state.loadedModelName = state.status?.model_name || null;
    state.neurons = null;
    state.lens = null;
    state.cartograph = null;
    state.conceptMap = null;
    state.kl = null;
    state.editedStack = [];
    syncEditedSet();
    state.baselinePrompt = "";
    state.baselineTopWord = "";
    state.chatNonce += 1;
    state.patientThreadId = null;
    state.patientMessages = [];
    clearSelection();
    rebuild3DOrb();
    await refreshModelsAndStatus();
    await loadChatScope(true);
    renderChatLog();
    if (!els.historyPopover.hidden) await loadHistoryPopover();
    await runPrimaryAction(true);
  } catch (e) {
    els.hudHover.textContent = `Error: ${e.message}`;
    await refreshModelsAndStatus().catch(() => {});
  } finally {
    setBusy(null);
  }
});

async function boot() {
  syncSliderUI();
  refreshSelectionUI();
  requestAnimationFrame(animate);

  let pollLoopRunning = false;
  const startPollLoop = () => {
    if (pollLoopRunning) return;
    pollLoopRunning = true;
    const tick = async () => {
      await pollSync(false);
      const fast = Boolean(state.busy || state.status?.busy || state.status?.progress?.active);
      setTimeout(tick, fast ? 600 : 2000);
    };
    setTimeout(tick, 800);
  };

  try {
    const cfg = await api("GET", "/config");
    renderSettingsConfig(cfg);
    const models = await refreshModelsAndStatus();
    await loadChatScope(true);
    renderChatLog();
    startPollLoop();
    if (models.length === 0) {
      setGuide("No local models found yet. Point to a local folder or download a starter model from Hugging Face.");
      await openSettings("models");
    } else if (state.status?.loaded) {
      await runScan(false);
    } else if (state.status?.busy && String(state.status.busy_op || "").startsWith("load:")) {
      setGuide(`Loading ${String(state.status.busy_op).slice(5)} in background...`);
      updateHUD();
      return;
    } else {
      setBusy("読込中", `Loading ${models[0].name}...`);
      try {
        state.status = await api("POST", "/load", { model: models[0].path });
        state.loadedModelName = state.status?.model_name || null;
        await refreshModelsAndStatus();
        await loadChatScope(true);
        renderChatLog();
        await runScan(true);
      } finally {
        setBusy(null);
      }
    }
    await bumpSyncVer();
  } catch (e) {
    setBusy(null);
    els.syncBadge.textContent = "OFFLINE";
    els.hudHover.textContent = `Worker unreachable: ${e.message}`;
    startPollLoop();
  }
}

boot();
