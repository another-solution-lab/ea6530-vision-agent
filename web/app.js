"use strict";

const $ = (id) => document.getElementById(id);
let state = { cameras: [], tasks: [], events: [] };
let mode = "text",
  page = "",
  connected = false,
  pollRequest = null;
let searchResult = null,
  pendingSearch = null,
  chatPending = false;
const exampleInstruction = "有人穿红色上衣经过时提醒我";
const pendingTasks = new Set();
let detailSeq = 0,
  toastTimer,
  referenceUrl = "",
  eventSignature = "",
  taskSignature = "";
let referenceRect = null, draftReferenceRect = null, referenceImage = null, referenceDrag = null;
const pendingCameras = new Set();
const PLACEHOLDER = "等待摄像头画面";
const statusNames = {
  online: "在线",
  offline: "离线",
  active: "已启用",
  running: "运行中",
  stopped: "已停止",
  idle: "空闲",
  disabled: "已停用",
  paused: "已暂停",
  pending: "待确认",
  starting: "连接中",
  connecting: "连接中",
  ready: "就绪",
  enabled: "已启用",
  done: "已完成",
  finished: "已完成",
  completed: "已完成",
  failed: "失败",
  error: "异常",
  configured: "已配置",
  unknown: "待探测",
  unavailable: "不可用",
  detected: "已记录",
  confirmed: "已记录",
  filtered: "已过滤",
};

function el(tag, cls, value) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (value !== undefined && value !== null) node.textContent = String(value);
  return node;
}
function button(label, cls, fn) {
  const b = el("button", cls, label);
  b.type = "button";
  b.addEventListener("click", fn);
  return b;
}
function friendly(value, fallback = "待检测") {
  return statusNames[value] || value || fallback;
}
function chip(value, on = false, bad = false) {
  return el("span", "chip" + (on ? " on" : bad ? " bad" : ""), value);
}
function selectedCamera(id) {
  return state.cameras.find((c) => String(c.id) === String(id));
}
function isActive(t) {
  return (
    t?.active === true ||
    ["active", "enabled", "running", "deployed"].includes(t?.status)
  );
}
function cameraOnline(c) {
  return (
    c.online === true ||
    ["online", "running", "active", "streaming"].includes(c.status)
  );
}
function stamp(value) {
  if (value === null || value === undefined || value === "") return "—";
  const raw = typeof value === "number" && value < 1e12 ? value * 1000 : value;
  const d = new Date(raw);
  return Number.isNaN(d.getTime())
    ? String(value)
    : d.toLocaleString("zh-CN", {
        hour12: false,
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
}
function sameOrigin(path) {
  if (typeof path !== "string" || !path) return "";
  try {
    const url = new URL(path, location.href);
    return url.origin === location.origin && /^https?:$/.test(url.protocol)
      ? url.href
      : "";
  } catch {
    return "";
  }
}
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    $("toast").hidden = true;
  }, 3000);
}
async function call(path, data, options = {}) {
  const settings = { cache: "no-store", ...options };
  if (data !== undefined) {
    settings.method = "POST";
    settings.headers = { "X-Demo": "1", ...(settings.headers || {}) };
    if (data instanceof Blob) {
      settings.headers["Content-Type"] = "image/jpeg";
      settings.body = data;
    } else {
      settings.headers["Content-Type"] = "application/json";
      settings.body = JSON.stringify(data);
    }
  }
  let res;
  try {
    res = await fetch(path, settings);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw Error("暂时无法连接设备，请稍后重试。");
  }
  let obj;
  try {
    obj = await res.json();
  } catch {
    throw Error("设备未返回有效数据");
  }
  if (!res.ok) {
    const error = Error(obj.error || obj.detail || "设备请求失败（" + res.status + "）");
    error.status = res.status;
    throw error;
  }
  return obj;
}
function empty(parent, message) {
  parent.replaceChildren(el("div", "empty", message));
}
function choosePage() {
  const previous = page;
  const key = location.hash.slice(1);
  page = ["cameras", "search", "tasks", "logs", "settings"].includes(key) ? key : "cameras";
  document.querySelectorAll(".page").forEach((s) => {
    s.hidden = s.id !== page;
  });
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.dataset.page === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  syncLive();
  if (previous === "search" && page !== "search") leaveSearch();
  if (page === "search") {
    renderEvents();
    void pollRanking(searchResult);
  }
  if (previous !== page && (previous === "tasks" || page === "tasks")) resetAlertHistory();
  if (page === "logs") loadLogs();
  else stopLogRequest();
  if (page === "settings") loadSettings();
  else {
    suspendSettings();
    if ($("directoryDialog").open) $("directoryDialog").close();
  }
}
function renderTaskCameraSelect() {
  const select = $("taskCamera");
  const rows = state.cameras.map((c) => [String(c.id), c.name]);
  const sig = JSON.stringify(rows);
  if (select.dataset.cameras === sig) return;
  const previous = select.value;
  select.dataset.cameras = sig;
  select.replaceChildren();
  if (!rows.length) select.add(new Option("尚无可用摄像头", ""));
  rows.forEach(([id, name]) => select.add(new Option(name, id)));
  if (rows.some(([id]) => id === previous)) select.value = previous;
}
function cameraCard(c) {
  const card = el("article", "camera-card");
  card.dataset.camera = String(c.id);
  const title = el("div", "camera-title");
  title.append(el("h2", "cam-name"), el("span", "chip cam-status"));
  const frame = el("div", "video-frame");
  const message = el("span", "no-image", PLACEHOLDER);
  const video = el("video", "grid-video");
  video.muted = true;
  video.autoplay = true;
  video.playsInline = true;
  video.setAttribute("aria-label", c.name + "实时视频");
  video.addEventListener("live-state", ({ detail }) => {
    message.hidden = detail.state === "playing";
    message.textContent = detail.message || PLACEHOLDER;
  });
  const exit = button("退出全屏", "fullscreen-exit", exitCameraFullscreen);
  frame.append(video, message, exit);
  const meta = el("div", "camera-meta"),
    info = el("small", "cam-time"),
    actions = el("div", "camera-actions");
  const live = button("全屏", "secondary cam-live", () =>
    fullscreenCamera(frame, video),
  );
  const toggle = button("事件检测", "toggle-control cam-toggle", () =>
    cameraAction(card.dataset.camera),
  );
  const remove = button("删除", "danger-link cam-delete", () =>
    confirmCameraRemoval(card.dataset.camera),
  );
  remove.setAttribute("aria-label", "删除摄像头“" + c.name + "”");
  actions.append(live, toggle, remove);
  const metaLabels = el("div", "camera-labels");
  metaLabels.append(info, el("small", "cam-motion"), el("small", "cam-model"));
  meta.append(metaLabels, actions);
  const error = el("p", "camera-error");
  error.hidden = true;
  card.append(title, frame, meta, error);
  return card;
}
function renderCameras() {
  const grid = $("cameraGrid"),
    cameras = state.cameras;
  const counts = { online: 0, offline: 0, paused: 0, connecting: 0 };
  for (const c of cameras) counts[cameraGroup(c)]++;
  $("addCamera").disabled = cameras.length >= 8;
  const autoColumns = cameras.length > 4 ? 4 : cameras.length > 1 ? 2 : 1;
  grid.style.setProperty(
    "--columns",
    $("gridColumns").value === "auto"
      ? autoColumns
      : Number($("gridColumns").value),
  );
  const summary = [
    ["已添加", cameras.length + " / " + (state.capacity?.cameras || 8)],
    ["在线", counts.online],
    ["离线", counts.offline],
  ];
  if (counts.paused) summary.push(["暂停", counts.paused]);
  if (counts.connecting) summary.push(["连接中", counts.connecting]);
  const countsNode = $("cameraCounts");
  const signature = JSON.stringify(summary);
  if (countsNode.dataset.summary !== signature || !countsNode.firstElementChild) {
    countsNode.replaceChildren(...summary.map(([label, value]) => {
      const item = el("span", "count-item");
      item.append(label + " ", el("strong", "", value));
      return item;
    }));
    countsNode.dataset.summary = signature;
  }
  if (!cameras.length) {
    grid.querySelectorAll("video").forEach((v) => window.LiveGrid?.detach(v));
    empty(grid, "尚无摄像头。添加摄像头后即可查看实况。");
    return;
  }
  grid.querySelectorAll(".empty").forEach((n) => n.remove());
  const existing = new Map(
    [...grid.children].map((n) => [n.dataset.camera, n]),
  );
  cameras.forEach((c) => {
    const id = String(c.id);
    let node = existing.get(id);
    if (!node) {
      node = cameraCard(c);
      grid.append(node);
    }
    existing.delete(id);
    node.querySelector(".cam-name").textContent = c.name;
    const badge = node.querySelector(".cam-status"),
      online = cameraOnline(c);
    badge.textContent = {
      online: "在线",
      offline: "离线",
      paused: "已暂停",
      connecting: "连接中",
    }[cameraGroup(c)];
    badge.className =
      "chip cam-status" + (online ? " on" : c.error ? " bad" : "");
    const t = node.querySelector(".cam-toggle");
    t.setAttribute("aria-pressed", String(c.motion_enabled === true));
    t.title = c.motion_enabled ? "关闭本路事件检测" : "开启本路事件检测";
    t.disabled =
      pendingCameras.has(id) || typeof c.motion_enabled !== "boolean";
    node.querySelector(".cam-delete").disabled = pendingCameras.has(id);
    node.querySelector(".cam-motion").textContent =
      c.motion_enabled === true
        ? "移动侦测已开启"
        : c.motion_enabled === false
          ? "移动侦测已暂停"
          : "移动侦测状态待确认";
    const cameraModel = node.querySelector(".cam-model");
    const device = c.metadata?.onvif;
    cameraModel.textContent = [device?.manufacturer, device?.model].filter(Boolean).join(" · ");
    cameraModel.hidden = !cameraModel.textContent;
    cameraModel.title = device?.source === "ws_discovery" ? "设备型号来自 ONVIF 广播，已验证 RTSP 视频" : "";
    node.querySelector(".cam-time").textContent =
      "最近画面　" + stamp(c.last_frame_at);
    node.querySelector(".cam-live").hidden = !online;
    const err = node.querySelector(".camera-error");
    err.hidden = !c.error;
    err.textContent = c.error || "";
    const video = node.querySelector("video");
    if (c.last_frame_at && !video.poster && sameOrigin(c.preview_url))
      video.poster = sameOrigin(c.preview_url);
    if (!c.active || !online) {
      const msg = node.querySelector(".no-image");
      msg.hidden = false;
      msg.textContent = c.active ? badge.textContent : "监看已暂停";
    }
  });
  existing.forEach((node) => {
    window.LiveGrid?.detach(node.querySelector("video"));
    node.remove();
  });
  syncLive();
}
$("gridColumns").onchange = renderCameras;
function cameraGroup(c) {
  if (
    c.active === false ||
    ["paused", "stopped", "disabled"].includes(c.status)
  )
    return "paused";
  if (cameraOnline(c)) return "online";
  if (
    ["starting", "connecting", "configured", "queued", "pending"].includes(
      c.status,
    )
  )
    return "connecting";
  return "offline";
}
function syncLive() {
  const visible = page === "cameras" && !document.hidden;
  document.querySelectorAll("#cameraGrid .camera-card").forEach((card) => {
    const c = selectedCamera(card.dataset.camera),
      v = card.querySelector("video");
    if (visible && c && cameraOnline(c)) {
      window.LiveGrid?.attach(v, String(c.id));
    } else window.LiveGrid?.detach(v);
  });
  if (page !== "cameras" && (document.fullscreenElement || document.webkitFullscreenElement)?.classList.contains("video-frame")) {
    exitCameraFullscreen();
  }
}
async function cameraAction(id) {
  const c = selectedCamera(id);
  if (!c || pendingCameras.has(id) || typeof c.motion_enabled !== "boolean")
    return;
  const active = !c.motion_enabled;
  pendingCameras.add(id);
  renderCameras();
  try {
    await call("/api/camera/detection", { camera_id: c.id, active });
    if (pollRequest) await pollRequest;
    const current = selectedCamera(id);
    if (current) current.motion_enabled = active;
    renderCameras();
    await refresh();
  } catch (e) {
    toast(e.message);
  } finally {
    pendingCameras.delete(id);
    renderCameras();
  }
}
function confirmCameraRemoval(id) {
  const camera = selectedCamera(id);
  if (!camera || pendingCameras.has(id)) return;
  const dialog = $("deleteCameraDialog");
  dialog.dataset.camera = String(id);
  $("deleteCameraImpact").textContent =
    "删除“" +
    camera.name +
    "”将停止该路监看和移动侦测，并移除关联的检测任务。已记录的事件、短片和运行日志会保留。";
  $("deleteCameraError").textContent = "";
  dialog.showModal();
}
$("deleteCameraDialog").addEventListener("cancel", (e) => {
  if ($("deleteCameraConfirm").disabled) e.preventDefault();
});
$("deleteCameraConfirm").onclick = async () => {
  const dialog = $("deleteCameraDialog"),
    id = dialog.dataset.camera,
    camera = selectedCamera(id);
  if (!camera || pendingCameras.has(id)) return;
  pendingCameras.add(id);
  $("deleteCameraConfirm").disabled = $("deleteCameraCancel").disabled = true;
  $("deleteCameraError").textContent = "";
  renderCameras();
  try {
    await call("/api/camera/delete", { camera_id: camera.id });
    if (pollRequest) await pollRequest;
    state.cameras = state.cameras.filter((c) => String(c.id) !== id);
    state.tasks = state.tasks.filter((t) => String(t.camera_id) !== id);
    renderRegistry();
    if (dialog.open && dialog.dataset.camera === id) dialog.close();
    toast("已删除摄像头“" + camera.name + "”");
    refresh();
  } catch (err) {
    $("deleteCameraError").textContent = err.message;
  } finally {
    pendingCameras.delete(id);
    $("deleteCameraConfirm").disabled = $("deleteCameraCancel").disabled =
      false;
    renderCameras();
  }
};
async function fullscreenCamera(frame, video) {
  try {
    if (frame.requestFullscreen) await frame.requestFullscreen();
    else if (frame.webkitRequestFullscreen) frame.webkitRequestFullscreen();
    else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
    else toast("当前浏览器不支持视频全屏。");
  } catch {
    toast("浏览器未能进入全屏，请重试。");
  }
}
function exitCameraFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else if (document.webkitFullscreenElement) document.webkitExitFullscreen();
}
let setupToken = "", setupBusy = "", setupSeq = 0;

function cancelDraft(token) {
  if (token) call("/api/camera/setup/cancel", {token}).catch(() => {});
}
function setupMessage(text = "", error = false) {
  $("setupMessage").className = error ? "message error" : "message";
  $("setupMessage").textContent = text;
}
function renderSetup() {
  const preview = Boolean(setupToken), busy = Boolean(setupBusy);
  $("setupStageText").textContent = preview ? "2 / 2 · 确认位置" : "1 / 2 · 连接摄像头";
  $("setupConnection").hidden = preview;
  $("setupConnection").disabled = preview || setupBusy === "check";
  $("setupPosition").hidden = !preview;
  $("setupPosition").disabled = !preview || setupBusy === "add";
  $("deviceList").disabled = $("scanDevices").disabled = busy;
  $("checkCamera").type = preview ? "button" : "submit";
  $("saveCamera").type = preview ? "submit" : "button";
  $("checkCamera").hidden = preview;
  $("checkCamera").disabled = busy || !$("deviceList").value;
  $("checkCamera").textContent = setupBusy === "check" ? "正在检测…" : "检测";
  $("backCameraSetup").hidden = $("saveCamera").hidden = !preview;
  $("backCameraSetup").disabled = $("closeCameraSetup").disabled = setupBusy === "add";
  $("saveCamera").disabled = !preview || busy || !$("cameraName").value.trim();
  $("saveCamera").textContent = setupBusy === "add" ? "正在添加…" : "添加";
  $("refreshSetupPreview").disabled = !preview || busy;
}

async function scanDevices() {
  const seq = ++setupSeq;
  const list = $("deviceList"), previous = list.value;
  setupBusy = "scan";
  renderSetup();
  setupMessage();
  $("discoveryStatus").textContent = "正在搜索局域网摄像头…";
  try {
    const {devices} = await call("/api/camera/onvif/discover", {});
    if (seq !== setupSeq) return;
    list.replaceChildren(new Option("请选择摄像头", ""));
    for (const dev of devices) {
      const label = [dev.hardware || dev.name, dev.ip].filter(Boolean).join(" · ");
      list.add(new Option(label || dev.address, dev.address));
    }
    if (previous && devices.some(d => d.address === previous)) list.value = previous;
    else if (devices.length === 1) list.value = devices[0].address;
    if (list.value !== previous) $("onvifPassword").value = "";
    $("discoveryStatus").textContent = devices.length
      ? "已发现 " + devices.length + " 台摄像头。"
      : "未发现摄像头。请检查相机是否在同一局域网并已启用 ONVIF 发现，再重新搜索。";
  } catch (e) {
    if (seq !== setupSeq) return;
    list.replaceChildren(new Option("请选择摄像头", ""));
    $("onvifPassword").value = "";
    $("discoveryStatus").textContent = e.message;
  } finally {
    if (seq === setupSeq) { setupBusy = ""; renderSetup(); }
  }
}

async function updateSetupPreview() {
  if (setupBusy) return;
  const previous = setupToken;
  const seq = ++setupSeq;
  setupBusy = previous ? "refresh" : "check";
  setupMessage(previous ? "正在刷新画面…" : "正在验证视频并获取当前画面…");
  renderSetup();
  let received;
  try {
    const address = $("deviceList").value;
    const payload = previous ? {token: previous} : {
      address, username: $("onvifUser").value, password: $("onvifPassword").value,
    };
    received = await call("/api/camera/setup/" + (previous ? "refresh" : "check"), payload);
    if (seq !== setupSeq) { cancelDraft(received.token); return; }
    if (!received.token || typeof received.preview !== "string" || !received.preview.startsWith("data:image/jpeg;base64,"))
      throw Error("未能显示验证画面，请重新检测。");
    const image = new Image();
    image.src = received.preview;
    await image.decode();
    if (seq !== setupSeq) { cancelDraft(received.token); return; }
    setupToken = received.token;
    $("setupPreview").src = image.src;
    $("onvifPassword").value = "";
    if (!previous) $("cameraName").value = "";
    setupMessage(previous ? "画面已刷新。" : "");
  } catch (e) {
    if (seq !== setupSeq) return;
    if (received && received.token !== previous) cancelDraft(received.token);
    setupMessage(e.message, true);
  } finally {
    if (seq === setupSeq) {
      setupBusy = "";
      renderSetup();
      if (!previous && setupToken) $("cameraName").focus();
    }
  }
}
async function saveSetup() {
  const name = $("cameraName").value.trim();
  if (setupBusy || !setupToken || !name) return;
  setupBusy = "add";
  renderSetup();
  setupMessage();
  try {
    const result = await call("/api/camera/setup/add", {token: setupToken, name});
    setupToken = "";
    $("cameraDialog").close();
    toast(result.reply || "摄像头已接入");
    void refresh();
  } catch (e) {
    setupMessage(e.message, true);
  } finally {
    setupBusy = "";
    renderSetup();
  }
}
function leaveSetupPreview() {
  ++setupSeq;
  cancelDraft(setupToken);
  setupToken = setupBusy = "";
  $("setupPreview").removeAttribute("src");
  $("cameraName").value = "";
  setupMessage();
  renderSetup();
}
$("scanDevices").onclick = scanDevices;
$("backCameraSetup").onclick = () => { leaveSetupPreview(); $("onvifPassword").focus(); };
$("refreshSetupPreview").onclick = updateSetupPreview;
$("deviceList").onchange = () => { $("onvifPassword").value = ""; setupMessage(); renderSetup(); };
$("cameraName").oninput = renderSetup;
$("cameraForm").onsubmit = e => {
  e.preventDefault();
  if (setupBusy || !$("cameraForm").reportValidity()) return;
  if (setupToken) saveSetup(); else updateSetupPreview();
};
$("addCamera").onclick = () => {
  $("cameraForm").reset();
  $("deviceList").replaceChildren(new Option("请选择摄像头", ""));
  $("cameraDialog").showModal();
  scanDevices();
};
$("closeCameraSetup").onclick = () => $("cameraDialog").close();
$("cameraDialog").addEventListener("cancel", e => { if (setupBusy === "add") e.preventDefault(); });
$("cameraDialog").addEventListener("close", () => {
  leaveSetupPreview();
  $("onvifPassword").value = $("onvifUser").value = "";
});

function eventCaption(event) {
  const evidence = event.description_evidence;
  if (!(evidence?.observations >= 2) || !Array.isArray(evidence.labels)) return "";
  const labels = evidence.labels.filter((item) => item?.support >= 2 && typeof item.label === "string" && item.label.trim());
  const garments = new Set(["dark", "light", "red", "blue", "green", "yellow", "camo"]);
  const subjects = [];
  if (labels.some((item) => item.id === "person")) {
    const garment = labels.find((item) => garments.has(item.id));
    subjects.push(garment ? "穿" + garment.label + "的人" : "有人");
  }
  for (const item of labels) {
    if (item.id !== "person" && !garments.has(item.id)) subjects.push(item.label);
  }
  if (subjects.length > 1 && subjects[0] === "有人") subjects[0] = "人影";
  return subjects.length ? "疑似" + [...new Set(subjects)].join("、") : "";
}
function eventAlertLabel(alert) {
  if (!alert || typeof alert !== "object") return "";
  const condition = (alert.scores?.rule_kind ? alert.label : null) || alert.condition || alert.plan?.condition || alert.label || alert.scenario_name;
  if (typeof condition === "string" && condition.trim()) {
    const name = condition.trim();
    return alert.type === "semantic" && !name.startsWith("疑似") ? "疑似" + name : name;
  }
  if (alert.type === "parcel") return "疑似送件";
  const title = alert.title === "疑似有人抱纸箱" ? "" : alert.title;
  const names = [alert.task_display_name, alert.task_name, alert.display_name,
    alert.task?.display_name, alert.task?.name, title,
    ["semantic", "visual_semantic"].includes(alert.type) ? "视觉任务告警" : alert.type];
  return names.find((name) => typeof name === "string" && name.trim())?.trim() || "";
}
const recentLimitInput = $("recentLimit");
const recentLimitKey = "ea6530.recentEventLimit";
const defaultRecentLimit = Number(recentLimitInput.defaultValue);
let recentLimit = defaultRecentLimit;
let recentLimitTimer;

function validRecentLimit(value) {
  const number = Number(value);
  return /^\d+$/.test(value) && Number.isSafeInteger(number) &&
    number >= Number(recentLimitInput.min) && number <= Number(recentLimitInput.max);
}
try {
  const stored = localStorage.getItem(recentLimitKey);
  if (stored !== null && validRecentLimit(stored)) recentLimit = Number(stored);
} catch { /* Browser storage can be disabled. */ }
recentLimitInput.value = String(recentLimit);

function applyRecentLimit(commit) {
  clearTimeout(recentLimitTimer);
  const value = recentLimitInput.value;
  if (!validRecentLimit(value)) {
    if (commit) {
      recentLimitInput.value = String(recentLimit);
      toast("请输入 1 至 200 的整数。");
    }
    return;
  }
  const next = Number(value);
  if (commit) recentLimitInput.value = String(next);
  if (next === recentLimit) return;
  recentLimit = next;
  try { localStorage.setItem(recentLimitKey, String(next)); } catch { /* In-memory setting still applies. */ }
  renderEvents();
}
recentLimitInput.addEventListener("input", () => {
  clearTimeout(recentLimitTimer);
  recentLimitTimer = setTimeout(() => applyRecentLimit(false), 250);
});
recentLimitInput.addEventListener("blur", () => applyRecentLimit(true));
recentLimitInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    applyRecentLimit(true);
  }
});

function createEventCard(event) {
  const card = button("", "event-card", () => showEvent(event));
  const thumb = el("div", "event-thumb");
  card.dataset.event = String(event.id);
  const imgUrl = sameOrigin(
    event.matched_image || event.image || event.thumbnail,
  );
  if (imgUrl) {
    const img = el("img");
    img.loading = "lazy";
    img.src = imgUrl;
    img.alt = "事件 " + event.id + " 的关键帧";
    thumb.append(img);
    const person=event.matched_person;
    if(Array.isArray(person?.bbox)&&person.bbox.length===4&&person.width>0&&person.height>0){
      thumb.classList.add("has-match");
      const ns="http://www.w3.org/2000/svg",svg=document.createElementNS(ns,"svg"),rect=document.createElementNS(ns,"rect");
      svg.setAttribute("viewBox",`0 0 ${person.width} ${person.height}`);svg.setAttribute("aria-hidden","true");svg.classList.add("match-outline");
      const [x0,y0,x1,y1]=person.bbox;for(const [k,v]of Object.entries({x:x0,y:y0,width:x1-x0,height:y1-y0}))rect.setAttribute(k,String(v));
      svg.append(rect);thumb.append(svg,el("small","match-caption","相关人物"));
    }
  } else thumb.append(el("span", "no-image", "暂无关键帧"));
  const info = el("div", "event-info"),
    camera =
      event.camera_name || event.source_name || event.name || "来源待确认";
  const caption = eventCaption(event);
  if (event.deep_match === "uncertain") info.append(el("small","deep-possible","待确认："+(event.deep_unclear?.[0] || "尚未确认全部条件")));
  if (event.deep_facts?.length) info.append(el("small","deep-evidence",event.deep_facts.join("；")));
  if (caption) info.append(el("strong", "event-description", caption));
  const labels = new Set((Array.isArray(event.alerts) ? event.alerts : []).map(eventAlertLabel).filter(Boolean));
  if (labels.size) {
    const tags = el("div", "event-alert-tags");
    for (const label of labels) tags.append(chip(label, true));
    info.append(tags);
  }
  const source = el("div", "event-source");
  source.append(el("span", "event-camera-name", camera),
    el("small", "", stamp(event.time ?? event.ts ?? event.started_at)));
  info.append(source);
  card.append(thumb, info);
  return card;
}

function rankingActive(ranking) {
  return ranking?.id && ["queued", "running", "pending"].includes(ranking.state);
}

function isFilteredSearch(ranking) {
  return ranking?.deep_search || ranking?.method === "clip_then_internvl_filter" || ranking?.method === "structured_hybrid";
}

function canContinue(ranking) {
  return Number.isInteger(ranking?.batch_end) &&
    ((ranking.deep_search && ranking.state === "paused") || (ranking.state === "completed" && ranking.has_more === true) || (ranking.state === "unavailable" && ranking.retryable === true));
}

function renderRanking() {
  const result = searchResult, rank = result?.ranking;
  const status = $("rankingStatus");
  const previewOnly = rank?.method === "clip_preview" && !rank.id;
  status.hidden = !rank?.id && !previewOnly;
  const deep = rank?.deep_search === true;
  const eligible = mode === "text" && !pendingSearch && !result?.detached && rank?.deep_available;
  $("startDeepSearch").hidden = !eligible;
  $("startDeepSearch").disabled = !!result?.deepPending;
  $("startDeepSearch").textContent = result?.deepPending ? "正在准备查找…" : "没找到？深度搜索";
  $("pauseDeepSearch").hidden = !deep || !rankingActive(rank);
  $("pauseDeepSearch").disabled = !!result?.pausePending;
  $("deepSearchHint").hidden = mode !== "text" || !(eligible || deep);
  $("deepSearchContext").hidden = mode !== "text" || !(eligible || deep);
  const scope = rank?.search_scope || {}, camera = selectedCamera(scope.camera_id)?.name || (scope.camera_id ? "指定摄像头" : "全部摄像头");
  const period = scope.start_ts || scope.end_ts ? (scope.start_ts ? stamp(scope.start_ts) : "最早记录") + " 至 " + (scope.end_ts ? stamp(scope.end_ts) : "最新记录") : "全部时间";
  $("deepSearchContext").textContent = "查找条件：" + (rank?.search_query || "") + " · " + camera + " · " + period;
  $("deepResultTabs").hidden = !deep;
  if (deep) {
    for (const [id,yes] of [["deepQuickResults",!!result.showOriginal],["deepMatchedResults",!result.showOriginal]]) {
      $(id).classList.toggle("selected",yes);$(id).setAttribute("aria-pressed",String(yes));
    }
    $("deepQuickResults").textContent = "快速结果（" + result.originalResult.hits.length + "）";
    $("deepMatchedResults").textContent = "深度结果（" + result.hits.length + "）";
  }
  if (status.hidden) return;
  if (deep) {
    $("rankingLabel").textContent = rank.waiting_for_device ? "等待设备空闲" :
      ({queued:"准备深度搜索",running:"正在查找更多画面",paused:"查找已暂停",completed:rank.exhausted ? "当前范围查找完毕" : "本轮查找完成",unavailable:"查找暂时中断",cancelled:"查找已停止"}[rank.state] || "深度搜索");
    const more=$("searchMore");more.hidden=result.detached || !canContinue(rank);
    more.disabled=!!result.morePending || !!result.needsSnapshot || (rank.state === "paused" && rank.resume_ready === false);
    more.textContent=result.morePending ? "正在继续…" : rank.state === "paused" ? (rank.resume_ready === false ? "当前画面正在结束…" : "继续本轮查找") : rank.state === "unavailable" ? "重试本轮" : "继续查找（10个事件）";
    const size=Math.max(0,rank.batch_end-(rank.batch_start || 1)+1), finished=Math.max(0,Math.min(size,rank.screened_count-(rank.batch_start || 1)+1));
    $("rankingCounts").hidden=false;
    $("rankingCounts").textContent="本轮已查 " + finished + " / " + size + " 个事件 · 累计已查 " + rank.screened_count + " / " + rank.candidate_count + " 个 · 找到 " + rank.accepted_count + " 条" + (rank.uncertain_count ? " · " + rank.uncertain_count + " 条可能相关" : "");
    $("rankingBar").hidden=false;$("rankingBar").value=rank.percent;$("rankingPercent").textContent="本轮 " + Math.floor(rank.percent) + "%";
    let message=rankingActive(rank) ? "正在核对第 " + (rank.screened_count+1) + " 个事件的细节。匹配结果会陆续显示；未确认的画面单独保留。" : rank.state === "paused" ? "已保留找到的结果与查找进度，继续时不重复检查已完成的事件。" :
      rank.exhausted ? "已查完本次范围内可检索的事件；没有明确匹配不代表现场一定没有发生。" : "本轮新增 " + rank.batch_added + " 条；可继续查找下一批，或调整描述与时间范围。";
    $("rankingMessage").classList.toggle("error",rank.state === "unavailable");
    $("rankingMessage").textContent=result.statusMessage || (rank.state === "unavailable" ? rank.reason : message);
    return;
  }
  $("rankingMessage").classList.toggle("error", ["failed", "unavailable"].includes(rank.state));
  if (rank.method === "clip_similarity" || rank.method === "structured_hybrid") {
    $("rankingLabel").textContent = rank.state === "cancelled" ? "检索已停止" : !result.hits.length ? "本次未找到相关事件" :
      rank.method === "clip_similarity" ? "已找到相似画面" : "已找到相关事件";
    $("searchMore").hidden = result.detached || !canContinue(rank);
    $("searchMore").disabled = !!result.morePending || !!result.deepPending;
    $("searchMore").textContent = result.morePending ? "正在加载…" : "检索更多（10条）";
    $("rankingCounts").hidden = false;
    $("rankingCounts").textContent = "已显示 " + result.hits.length + " 条" +
      (rank.has_more ? " · 还有更多结果" : " · 本次结果已全部显示");
    $("rankingBar").hidden = true;
    $("rankingPercent").textContent = "";
    $("rankingMessage").textContent = result.statusMessage || (rank.method === "clip_similarity" ?
      "按画面相似程度排序，可直接浏览或查看关联短片。" : "按当前描述与时间范围查找，可直接查看事件证据。");
    return;
  }
  const labels = {queued:"等待排序", pending:"等待排序", running:"正在按相关度排序",
    completed:"排序完成", partial:"排序部分完成", failed:"排序未完成",
    unavailable:"排序暂不可用", cancelled:"排序已取消"};
  const filtered = isFilteredSearch(rank);
  const filterLabels = {queued:"等待筛选", pending:"等待筛选", running:"正在筛选候选事件",
    completed:rank.has_more ? "本批检索完成" : "检索完成", partial:"检索部分完成",
    failed:"检索未完成", unavailable:"筛选暂不可用", cancelled:"检索已取消"};
  $("rankingLabel").textContent = previewOnly ? "向量初选" : result.detached ? "检索已停止" :
    filtered ? filterLabels[rank.state] || "正在检索" : labels[rank.state] || "相关度排序";
  const more = $("searchMore");
  more.hidden = result.detached || !canContinue(rank);
  more.disabled = !!result.morePending || !!result.needsSnapshot;
  more.textContent = result.morePending ? "正在请求…" : rank.state === "unavailable" ? "重试本批" : "检索更多";
  const counts = $("rankingCounts");
  counts.hidden = !filtered;
  if (filtered) {
    const parts = [];
    if (Number.isInteger(rank.batch_start) && rank.batch_start > 0 && Number.isInteger(rank.batch_end)) {
      const size = rank.batch_end - rank.batch_start + 1;
      parts.push("本批第 " + rank.batch_start + "～" + rank.batch_end + " 条");
      if (Number.isInteger(rank.screened_count)) {
        const finished = Math.max(0, Math.min(size, rank.screened_count - rank.batch_start + 1));
        parts.push("本批已筛选 " + finished + " / " + size + " 条");
      }
    }
    if (Number.isInteger(rank.accepted_count)) parts.push("累计保留 " + rank.accepted_count + " 条");
    if (rank.state === "completed" && Number.isInteger(rank.batch_added)) parts.push("本批新增 " + rank.batch_added + " 条");
    if (rankingActive(rank) && rank.batch_start === 1 && rank.screened_count < rank.batch_end)
      parts.push("列表含待筛选的首批候选");
    counts.textContent = parts.join(" · ");
  }
  const bar = $("rankingBar"), percent = rank.percent;
  bar.hidden = previewOnly;
  if (!previewOnly && Number.isFinite(percent) && percent >= 0 && percent <= 100) {
    bar.value = percent;
    $("rankingPercent").textContent = Math.floor(percent) + "%";
  } else {
    bar.removeAttribute("value");
    $("rankingPercent").textContent = "";
  }
  $("rankingMessage").textContent = result.statusMessage ||
    (["failed", "partial", "unavailable"].includes(rank.state) ? rank.reason || "已保留当前显示的结果。" : "");
}

function searchAttributeLabel(value) {
  const [key, raw] = String(value).split("=", 2);
  if (typeof raw !== "string") return "";
  const words = {black:"黑色",white:"白色",gray:"灰色",grey:"灰色",red:"红色",blue:"蓝色",yellow:"黄色",
    orange:"橙色",green:"绿色",brown:"棕色",purple:"紫色",pink:"粉色",male:"男性",female:"女性",
    young:"青年",adult:"成年人",middle:"中年",middle_aged:"中年",old:"老年",elderly:"老年",child:"儿童",
    cat:"猫",dog:"狗",pet:"猫狗",motor_vehicle:"机动车",non_motor_vehicle:"非机动车",bicycle:"自行车",
    car_bus_truck:"汽车",backpack:"背包",handbag:"手提包",umbrella:"伞",phone:"手机",laptop:"笔记本电脑"};
  if (key === "hat") return raw.toLowerCase() === "true" ? "戴帽子" : raw.toLowerCase() === "false" ? "未戴帽子" : "";
  if (key === "glasses") return raw.toLowerCase() === "true" ? "戴眼镜" : raw.toLowerCase() === "false" ? "未戴眼镜" : "";
  const labels = {upper:"上衣",lower:"下装",gender:"人物",age:"年龄段",carry:"携带",category:"类别",item:"物品"};
  if (!labels[key] || !raw) return "";
  const translated = raw.split("|").map(v => words[v]).filter(Boolean);
  return translated.length ? labels[key] + "：" + translated.join("或") : "";
}
let uncertainSignature="",uncertainAutoOpened="";
function renderUncertain() {
  const rank=searchResult?.ranking,host=$("deepUncertain"),grid=$("deepUncertainGrid");
  const hits=rank?.uncertain_hits || [];
  host.hidden=!rank?.deep_search || !!searchResult?.showOriginal || !hits.length;
  if(host.hidden){host.open=false;grid.replaceChildren();uncertainSignature="";return;}
  $("deepUncertainSummary").textContent=(rank.accepted_count ? "另有 " : "有 ") + hits.length + " 条可能相关，细节不足";
  if(!rank.accepted_count && uncertainAutoOpened!==rank.id){host.open=true;uncertainAutoOpened=rank.id;}
  const signature=rank.id+JSON.stringify(hits);
  if(host.open && signature!==uncertainSignature){grid.replaceChildren(...hits.map(createEventCard));uncertainSignature=signature;}
}
$("deepUncertain").ontoggle=renderUncertain;

function renderEvents() {
  const index=state.structured_index;
  $("searchCompleteness").hidden = !(mode==="text" && searchResult &&
    (Number(index?.stage1_pending || 0)+Number(index?.stage2_pending || 0)>0));
  renderRanking();
  renderUncertain();
  const waiting = !!pendingSearch && !searchResult;
  $("cancelSearch").textContent = "取消搜索";
  $("cancelSearch").hidden = searchResult?.ranking?.deep_search || !pendingSearch &&
    (!rankingActive(searchResult?.ranking) || searchResult?.detached);
  $("eventGrid").setAttribute("aria-busy", String(!!pendingSearch));
  const displayed = searchResult?.showOriginal ? searchResult.originalResult : searchResult;
  const list = displayed?.hits ?? (waiting ? [] : state.events.slice(0, recentLimit));
  const signature = pendingSearch || (searchResult ? list : JSON.stringify(list));
  $("resultsTitle").textContent = waiting ? "正在检索" : searchResult?.ranking?.deep_search ? (searchResult.showOriginal ? "快速结果" : "深度结果") : searchResult ? "搜索结果" : "最近事件";
  $("clearSearch").hidden = !searchResult && !waiting;
  $("recentLimitControl").hidden = !!searchResult || waiting;
  const ranking = displayed?.ranking;
  const counts = [list.length + " 条"];
  if (!isFilteredSearch(ranking) && Number.isInteger(ranking?.candidate_count) && ranking.candidate_count > list.length)
    counts.push("来自 " + ranking.candidate_count + " 个候选");
  if (ranking?.method === "clip_recall" && !ranking.id) counts.push("按 CLIP 相似度排序");
  const attributes = (displayed?.attributes || []).map(searchAttributeLabel).filter(Boolean);
  if (attributes.length) counts.push("条件 " + attributes.join("、"));
  $("resultsCount").textContent = waiting ? "" : counts.join(" · ");
  const grid = $("eventGrid");
  const focusedId = grid.contains(document.activeElement) ? document.activeElement.dataset.event : null;
  if (!list.length) {
    let message = waiting ? "正在检索事件…" : searchResult ? "本次查询没有匹配事件。" :
      "暂无活动记录。摄像头开启事件检测后，画面中的活动会自动入库。";
    if (state.startup && !searchResult) message = "设备正在准备，历史事件会自动恢复显示。";
    if (searchResult?.ranking?.deep_search && !searchResult.showOriginal) {
      message=rankingActive(ranking) ? "正在查找满足全部描述的画面，找到后会显示在这里。" : ranking.state === "paused" ? "本轮已暂停，尚未找到匹配画面。" : ranking.exhausted ? "已检查的事件中未发现明确匹配；可调整描述或时间范围。" : "本轮暂未找到明确匹配，可继续查找下一批。";
      if(ranking.uncertain_count)message+=" 下方有 " + ranking.uncertain_count + " 条可能相关画面，细节不足。";
    } else if (isFilteredSearch(ranking)) {
      if (rankingActive(ranking) || searchResult.morePending) message = "正在查找匹配事件…";
      else if (ranking.state === "completed" && ranking.has_more) message = "本批没有匹配事件，可继续检索。";
      else if (ranking.state !== "completed") message = "目前没有可显示的结果。";
    }
    if (grid.firstElementChild?.className !== "empty" || grid.firstElementChild.textContent !== message)
      empty(grid, message);
    displayed?.cards?.clear();
    eventSignature = signature;
    return;
  }
  if (signature === eventSignature) return;
  eventSignature = signature;
  if (!searchResult) {
    grid.replaceChildren(...list.map(createEventCard));
  } else {
    const previousCards = displayed.cards || new Map(), currentCards = new Map();
    let next = grid.firstElementChild;
    for (const event of list) {
      const key = String(event.id), previous = previousCards.get(key);
      const value = JSON.stringify(event);
      const card = previous?.value === value ? previous.card : createEventCard(event);
      currentCards.set(key, {card,value});
      if (card !== next) grid.insertBefore(card, next);
      next = card.nextElementSibling;
    }
    while (next) { const old = next; next = old.nextElementSibling; old.remove(); }
    displayed.cards = currentCards;
  }
  if (focusedId && document.activeElement.dataset.event !== focusedId) {
    for (const node of grid.children)
      if (node.dataset.event === focusedId) { node.focus({preventScroll:true}); break; }
  }
}

function applyRanking(result, update) {
  result.ranking = {...result.ranking, ...update};
  if (Array.isArray(update.hits)) {
    result.hits = update.hits;
    return;
  }
  if (!Array.isArray(update.order)) return;
  const remaining = new Map(result.hits.map(hit => [String(hit.id), hit]));
  const ordered = [];
  for (const id of update.order) {
    const key = String(id);
    if (remaining.has(key)) {
      ordered.push(remaining.get(key));
      remaining.delete(key);
    }
  }
  if (!isFilteredSearch(result.ranking)) ordered.push(...remaining.values());
  if (ordered.length !== result.hits.length || ordered.some((hit, index) => hit !== result.hits[index])) result.hits = ordered;
}

function stopRankingPoll(result) {
  if (!result) return;
  clearTimeout(result.timer);
  result.controller?.abort();
  result.controller = null;
}

function cancelRanking(ranking, morePending = false) {
  if (ranking?.id && (rankingActive(ranking) || morePending))
    void call("/api/search/ranking/" + encodeURIComponent(ranking.id) + "/cancel", {}).catch(() => {});
}

async function cancelPendingDeep(sourceId) {
  try { await call("/api/search/ranking/" + encodeURIComponent(sourceId) + "/deep/cancel", {}); } catch (_) {}
}
$("startDeepSearch").onclick = async () => {
  const original=searchResult, rank=original?.ranking;
  if(mode!=="text" || !rank?.deep_available || original.deepPending || pendingSearch)return;
  const request={cancelled:false};original.deepPending=true;original.deepRequest=request;original.statusMessage="";renderRanking();
  try {
    const deep=await call("/api/search/ranking/"+encodeURIComponent(rank.id)+"/deep",{after:rank.batch_end});
    if(request.cancelled || searchResult!==original || page!=="search" || mode!=="text") {cancelRanking(deep,true);return;}
    if(!deep.deep_search || deep.source_id!==rank.id)throw Error("查找结果与本次搜索不一致。");
    original.deepPending=false;original.deepRequest=null;
    searchResult={...original,ranking:deep,hits:deep.hits || [],attributes:[],originalResult:original,
      cards:new Map(),showOriginal:false,statusMessage:"",deepRequest:null,deepPending:false};
    renderEvents();if(rankingActive(deep) || deep.state==="paused" && !deep.resume_ready)void pollRanking(searchResult);
  } catch(error) {
    void cancelPendingDeep(rank.id);
    if(searchResult===original && !request.cancelled)original.statusMessage="未能开始深度搜索，快速结果已保留。"+error.message;
  } finally {
    original.deepPending=false;original.deepRequest=null;if(searchResult===original)renderRanking();
  }
};
$("deepQuickResults").onclick=()=>{if(searchResult?.originalResult){searchResult.showOriginal=true;renderEvents();}};
$("deepMatchedResults").onclick=()=>{if(searchResult?.originalResult){searchResult.showOriginal=false;renderEvents();}};
$("pauseDeepSearch").onclick=async()=>{
  const result=searchResult;if(!result?.ranking?.deep_search || result.pausePending)return;
  result.pausePending=true;stopRankingPoll(result);renderRanking();
  try {
    const update=await call("/api/search/ranking/"+encodeURIComponent(result.ranking.id)+"/pause",{});
    if(searchResult===result){applyRanking(result,update);result.statusMessage="";}
  }catch(error){if(searchResult===result)result.statusMessage="暂停查找失败。"+error.message;}
  finally {result.pausePending=false;if(searchResult===result){renderEvents();void pollRanking(result);}}
};

$("searchMore").onclick = async () => {
  const result = searchResult, rank = result?.ranking;
  if (!result || result.detached || result.morePending || result.deepPending || result.needsSnapshot || !canContinue(rank)) return;
  stopRankingPoll(result);
  result.morePending = true;
  result.statusMessage = "";
  renderRanking();
  try {
    const body = {after:rank.batch_end};
    if (rank.state === "unavailable") body.retry = true;
    const next = await call("/api/search/ranking/" + encodeURIComponent(rank.id) + "/more", body);
    if (result !== searchResult || result.detached || page !== "search") {
      cancelRanking(next);
      return;
    }
    if (next.id !== rank.id) throw Error("设备返回了其他搜索的进度。");
    applyRanking(result, next);
  } catch (error) {
    if (result !== searchResult || result.detached) return;
    if (error.status === 404 || error.status === 410) result.detached = true;
    result.statusMessage = error.status === 404 || error.status === 410 ?
      "本次检索已过期，请重新发起搜索。" : "继续检索失败，可重试。" + error.message;
  } finally {
    result.morePending = false;
    if (result === searchResult && !result.detached) {
      renderEvents();
      if (rankingActive(result.ranking)) void pollRanking(result);
    } else if (result === searchResult) renderEvents();
  }
};

async function pollRanking(result) {
  if (!result || result !== searchResult || result.detached || (!rankingActive(result.ranking) && !(result.ranking?.state === "paused" && !result.ranking?.resume_ready) && !result.needsSnapshot) ||
      result.controller || result.morePending || result.pausePending || page !== "search" || document.hidden) return;
  clearTimeout(result.timer);
  const id = result.ranking.id;
  const controller = new AbortController();
  result.controller = controller;
  let delay = 650;
  try {
    const update = await call("/api/search/ranking/" + encodeURIComponent(id), undefined, {signal:controller.signal});
    if (result !== searchResult || result.detached || controller.signal.aborted) return;
    if (String(update.id) !== String(id)) throw Error("排序记录与本次搜索不一致。");
    applyRanking(result, update);
    result.needsSnapshot = false;
    result.statusMessage = "";
    result.retryDelay = 0;
  } catch (error) {
    if (result !== searchResult || controller.signal.aborted) return;
    if (error.status === 404 || error.status === 410) {
      result.detached = true;
      result.statusMessage = "排序记录已不可用，已保留当前结果。";
    } else {
      result.statusMessage = "暂时无法更新排序进度，正在重试。";
      delay = result.retryDelay = Math.min(4000, (result.retryDelay || 550) * 2);
    }
  } finally {
    if (result.controller === controller) result.controller = null;
  }
  renderEvents();
  if (!result.detached && (rankingActive(result.ranking) || result.ranking?.state === "paused" && !result.ranking?.resume_ready || result.needsSnapshot))
    result.timer = setTimeout(() => pollRanking(result), delay);
}
function setMode(value) {
  if (mode !== value) clearSearch();
  mode = value;
  document.querySelectorAll("[data-mode]").forEach((b) => {
    const yes = b.dataset.mode === mode;
    b.classList.toggle("selected", yes);
    b.setAttribute("aria-pressed", yes);
  });
  $("textInput").hidden = mode !== "text";
  $("imageInput").hidden = mode !== "image";
  $("searchExamples").hidden = mode !== "text";
  $("searchMessage").textContent = "";
}
document
  .querySelectorAll("[data-mode]")
  .forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
$("reference").onchange = () => {
  clearSearch();
  referenceRect = draftReferenceRect = referenceImage = null;
  $("referenceTargetDialog").close();
  $("resetReferenceTarget").hidden = true;
  if (referenceUrl) URL.revokeObjectURL(referenceUrl);
  referenceUrl = "";
  const f = $("reference").files[0];
  $("filePreview").hidden = !f;
  if (f) {
    referenceUrl = URL.createObjectURL(f);
    $("referenceThumb").src = referenceUrl;
    $("fileName").textContent = f.name;
  }
};
function paintReferenceTarget() {
  if (!referenceImage) return;
  const canvas = $("referenceTargetCanvas"), ctx = canvas.getContext("2d");
  ctx.drawImage(referenceImage,0,0,canvas.width,canvas.height);
  const [x,y,w,h] = draftReferenceRect || [0,0,1,1];
  ctx.fillStyle = "#0008";
  ctx.beginPath();ctx.rect(0,0,canvas.width,canvas.height);
  ctx.rect(x*canvas.width,y*canvas.height,w*canvas.width,h*canvas.height);
  ctx.fill("evenodd");
  ctx.strokeStyle="#53d5ae";ctx.lineWidth=3;
  ctx.strokeRect(x*canvas.width,y*canvas.height,w*canvas.width,h*canvas.height);
  const valid=w*referenceImage.naturalWidth>=16 && h*referenceImage.naturalHeight>=16;
  $("applyReferenceTarget").disabled=!valid;
  $("referenceTargetMessage").textContent=valid ? "只使用框内区域查找相似画面。" : "所选区域太小，请重新框选。";
}
$("selectReferenceTarget").onclick = async () => {
  if (!referenceUrl) return;
  const source=referenceUrl, img=new Image();img.src=source;
  try {
    await img.decode();
    if (source!==referenceUrl) return;
    referenceImage=img;draftReferenceRect=referenceRect?.slice() || [0,0,1,1];referenceDrag=null;
    const canvas=$("referenceTargetCanvas"),scale=Math.min(1,800/Math.max(img.naturalWidth,img.naturalHeight));
    canvas.width=Math.max(1,Math.round(img.naturalWidth*scale));
    canvas.height=Math.max(1,Math.round(img.naturalHeight*scale));
    paintReferenceTarget();$("referenceTargetDialog").showModal();
  } catch { toast("无法读取图片，请重新选择。"); }
};
function referencePoint(event) {
  const box=$("referenceTargetCanvas").getBoundingClientRect();
  return [Math.min(1,Math.max(0,(event.clientX-box.left)/box.width)),Math.min(1,Math.max(0,(event.clientY-box.top)/box.height))];
}
$("referenceTargetCanvas").onpointerdown = event => {
  if (!referenceImage || event.button!==0) return;
  referenceDrag=referencePoint(event);
  event.currentTarget.setPointerCapture(event.pointerId);
};
$("referenceTargetCanvas").onpointermove = event => {
  if (!referenceDrag) return;
  const p=referencePoint(event),[x,y]=referenceDrag;
  draftReferenceRect=[Math.min(x,p[0]),Math.min(y,p[1]),Math.abs(x-p[0]),Math.abs(y-p[1])];
  paintReferenceTarget();
};
$("referenceTargetCanvas").onpointerup = () => {referenceDrag=null;};
$("referenceTargetCanvas").onpointercancel = () => {referenceDrag=null;};
$("referenceTargetFull").onclick = () => {draftReferenceRect=[0,0,1,1];paintReferenceTarget();};
$("applyReferenceTarget").onclick = () => {
  if (!referenceImage || $("applyReferenceTarget").disabled) return;
  referenceRect=draftReferenceRect.slice();
  const [x,y,w,h]=referenceRect, canvas=document.createElement("canvas");
  const scale=Math.min(1,1600/Math.max(referenceImage.naturalWidth*w,referenceImage.naturalHeight*h));
  canvas.width=Math.max(1,Math.round(referenceImage.naturalWidth*w*scale));
  canvas.height=Math.max(1,Math.round(referenceImage.naturalHeight*h*scale));
  canvas.getContext("2d").drawImage(referenceImage,x*referenceImage.naturalWidth,y*referenceImage.naturalHeight,
    referenceImage.naturalWidth*w,referenceImage.naturalHeight*h,0,0,canvas.width,canvas.height);
  $("referenceThumb").src=canvas.toDataURL("image/jpeg",.9);
  $("resetReferenceTarget").hidden=false;
  $("fileName").textContent=$("reference").files[0].name+" · 已框选目标";
  clearSearch();$("referenceTargetDialog").close();
};
$("resetReferenceTarget").onclick = () => {
  referenceRect=null;$("resetReferenceTarget").hidden=true;
  $("referenceThumb").src=referenceUrl;$("fileName").textContent=$("reference").files[0]?.name || "";
  clearSearch();
};
async function jpeg(file, rect = null) {
  if (file.size > 20 * 1024 * 1024) throw Error("请选择小于 20 MB 的图片。");
  const uri = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = uri;
    await img.decode();
    const [x,y,w,h] = rect || [0,0,1,1];
    const width = img.naturalWidth*w, height = img.naturalHeight*h;
    const scale = Math.min(1, 1600 / Math.max(width, height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, x*img.naturalWidth, y*img.naturalHeight, width, height, 0, 0, canvas.width, canvas.height);
    return await new Promise((resolve, reject) =>
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(Error("图片转换失败"))),
        "image/jpeg",
        0.94,
      ),
    );
  } finally {
    URL.revokeObjectURL(uri);
  }
}
function leaveSearch() {
  if (searchResult?.deepRequest) {searchResult.deepRequest.cancelled=true;void cancelPendingDeep(searchResult.ranking.id);}
  pendingSearch?.controller?.abort();
  if (pendingSearch?.slowTimer) clearTimeout(pendingSearch.slowTimer);
  pendingSearch = null;
  stopRankingPoll(searchResult);
  if (searchResult && !searchResult.detached && (rankingActive(searchResult.ranking) || searchResult.morePending)) {
    searchResult.detached = true;
    cancelRanking(searchResult.ranking, searchResult.morePending);
  }
  $("searchSubmit").textContent = "搜索事件";
}
function clearSearch() {
  leaveSearch();
  searchResult = null;
  $("searchMessage").textContent = "";
  $("searchRangeNotice").hidden = true;
  $("searchFeedback").hidden = true;
  renderEvents();
}
function searchTimeBounds() {
  const range = $("searchRange").value;
  if (range === "all") return {};
  if (range === "custom") {
    const first = $("searchStartDate").value, last = $("searchEndDate").value;
    if (!first || !last) throw Error("请选择开始日期和结束日期。");
    const start = new Date(first + "T00:00:00"), end = new Date(last + "T00:00:00");
    if (start > end) throw Error("开始日期不能晚于结束日期。");
    end.setDate(end.getDate() + 1);
    // Some time zones advance the clock at midnight on the selected end date.
    end.setHours(0, 0, 0, 0);
    if (!Number.isFinite(+start) || !Number.isFinite(+end)) throw Error("请选择有效的日期范围。");
    return {start_ts: start.getTime() / 1000, end_ts: end.getTime() / 1000};
  }
  const now = Date.now();
  const start = range === "today" ? new Date(now).setHours(0, 0, 0, 0) :
    now - (range === "week" ? 7 : 30) * 86400000;
  if (start === now) throw Error("今天刚开始，请稍后搜索。");
  return {start_ts: start / 1000, end_ts: now / 1000};
}
function updateSearchRange() {
  $("customDateRange").hidden = $("searchRange").value !== "custom";
  $("searchMessage").textContent = "";
  if (pendingSearch || searchResult) {
    clearSearch();
    $("searchRangeNotice").hidden = false;
  }
}
for (const id of ["searchRange", "searchStartDate", "searchEndDate"]) $(id).onchange = updateSearchRange;
$("searchForm").onsubmit = async (e) => {
  e.preventDefault();
  $("searchRangeNotice").hidden = true;
  const queryMode = mode,
    text = $("query").value.trim(),
    file = $("reference").files[0];
  if (mode === "text" && !text) {
    $("searchMessage").textContent = "请填写画面描述。";
    return;
  }
  if (mode === "image" && !file) {
    $("searchMessage").textContent = "请选择参考图片。";
    return;
  }
  let bounds;
  try {
    bounds = searchTimeBounds();
  } catch (err) {
    $("searchMessage").textContent = err.message;
    return;
  }
  const key = queryMode === "text" ? text : file;
  if (pendingSearch?.mode === queryMode && pendingSearch.key === key) return;
  leaveSearch();
  searchResult = null;
  const request = {mode: queryMode, key, controller: new AbortController()};
  pendingSearch = request;
  $("searchFeedback").hidden = false;
  $("searchFeedback").textContent = queryMode === "image" ? "正在查找相似画面…" : "正在查找相关事件…";
  request.slowTimer = setTimeout(() => {
    if (pendingSearch === request)
      $("searchFeedback").textContent = "设备正在处理本次搜索，你可以取消或更换条件。";
  }, 2500);
  $("searchSubmit").textContent = "正在搜索…";
  $("searchMessage").textContent = "";
  renderEvents();
  try {
    let path = "/api/search", input;
    if (queryMode === "text") {
      input = {text, ...bounds};
    } else {
      const params = new URLSearchParams(bounds).toString();
      path = "/api/upload-image" + (params ? "?" + params : "");
      input = await jpeg(file, referenceRect);
    }
    if (pendingSearch !== request) return;
    const response = await call(path, input, {signal:request.controller.signal});
    if (pendingSearch !== request) {
      cancelRanking(response.ranking);
      return;
    }
    searchResult = {
      hits: Array.isArray(response.hits) ? response.hits : [],
      attributes: Array.isArray(response.attributes) ? response.attributes : [],
      ranking: response.ranking,
    };
    const result = searchResult;
    // A cached job can finish before the initial CLIP response is delivered.
    if (isFilteredSearch(result.ranking) && !rankingActive(result.ranking) && Array.isArray(result.ranking.hits))
      applyRanking(result, result.ranking);
    result.needsSnapshot = !!result.ranking?.id && ["completed", "partial"].includes(result.ranking.state) &&
      !Array.isArray(result.ranking.hits) && result.hits.length > 1;
    if (rankingActive(result.ranking) || result.ranking?.state === "paused" && !result.ranking?.resume_ready || result.needsSnapshot) result.timer = setTimeout(() => pollRanking(result), 200);
  } catch (err) {
    if (pendingSearch === request) $("searchMessage").textContent = err.message;
  } finally {
    if (pendingSearch === request) {
      clearTimeout(request.slowTimer);
      pendingSearch = null;
      $("searchFeedback").hidden = true;
      $("searchSubmit").textContent = "搜索事件";
      renderEvents();
    }
  }
};
$("clearSearch").onclick = clearSearch;
$("cancelSearch").onclick = () => {
  leaveSearch();
  $("searchFeedback").hidden = false;
  $("searchFeedback").textContent = "搜索已取消，可以重新输入条件。";
  renderEvents();
};
$("removeReference").onclick = () => {
  clearSearch();
  $("reference").value = "";
  $("reference").dispatchEvent(new Event("change"));
};
for (const example of document.querySelectorAll("[data-search-example]")) {
  example.onclick = () => {
    $("query").value = example.dataset.searchExample;
    $("searchForm").requestSubmit();
  };
}
async function showEvent(summary) {
  const token = ++detailSeq,
    id = summary.id;
  const dialog = $("eventDialog"),
    host = $("eventDetail");
  host.replaceChildren(el("p", "muted", "正在读取事件…"));
  if (!dialog.open) dialog.showModal();
  try {
    const response = await call("/api/event/" + encodeURIComponent(id));
    if (!dialog.open || token !== detailSeq) return;
    const data = { ...summary, ...(response.event || response) },
      image = sameOrigin(summary.matched_image || data.image || data.thumbnail),
      video = sameOrigin(data.video || data.clip_url);
    host.replaceChildren();
    const meta = el("div", "detail-info");
    meta.append(
      el("span", "", data.camera_name || data.source_name || data.name || "—"),
      el("span", "", stamp(data.time ?? data.ts ?? data.started_at)),
      el("span", "", (data.title || "活动事件") + " · 事件 " + id),
    );
    host.append(meta);
    if (video) {
      const v = el("video");
      v.controls = true;
      v.playsInline = true;
      v.preload = "metadata";
      if (image) v.poster = image;
      const matched = (data.evidence || []).find(
        (f) => f.image === summary.matched_image,
      );
      const relative =
        Number.isFinite(summary.matched_offset) &&
        Number.isFinite(data.media_start_offset)
          ? summary.matched_offset - data.media_start_offset
          : null;
      const seek =
        summary.matched_seek ??
        matched?.seek ??
        relative ??
        summary.seek ??
        data.seek;
      if (Number.isFinite(seek) && seek >= 0) {
        if (summary.matched_image)
          meta.append(
            el("span", "", "匹配画面 · 短片第 " + seek.toFixed(2) + " 秒"),
          );
        v.addEventListener(
          "loadedmetadata",
          () => {
            if (v.isConnected)
              v.currentTime = Number.isFinite(v.duration)
                ? Math.min(seek, Math.max(0, v.duration - 0.02))
                : seek;
          },
          { once: true },
        );
      }
      v.src = video;
      host.append(v);
    } else if (image) {
      const img = el("img", "detail-img");
      img.alt = "事件关键帧";
      img.src = image;
      host.append(img);
    }
    const ruleAlert=(data.alerts||[]).find(a=>a.scores?.rule_kind);
    const ruleSummary=ruleAlert ? eventAlertLabel(ruleAlert)+"。连续观察 "+ruleAlert.scores.observations+" 次，条件持续 "+Number(ruleAlert.scores.duration_seconds).toFixed(1)+" 秒。" : null;
    const note = el(
      "p",
      "detail-note",
      ruleSummary || data.description || data.reason || "移动侦测记录的活动。",
    );
    host.append(note);
    if(ruleAlert){
      const facts=el("details");facts.append(el("summary","","查看判断依据"),el("p","detail-note","任务条件："+ruleAlert.condition));
      if(data.description)facts.append(el("p","detail-note",data.description));
      host.append(facts);
    }
    for (const alert of data.alerts || []) {
      const label = eventAlertLabel(alert);
      if (!label) continue;
      const details = [label, stamp(alert.time)];
      if (alert.title && alert.title !== label) details.push(alert.title);
      host.append(el("p", "detail-note", details.join(" · ")));
    }
    if (!video) host.append(el("p", "muted", "关联短片暂未就绪。"));
    const frames = Array.isArray(data.evidence)
      ? data.evidence
      : Array.isArray(data.frames)
        ? data.frames
        : [];
    if (frames.length > 1) {
      const strip = el("div", "detail-frames");
      frames.slice(0, 6).forEach((f) => {
        const src = sameOrigin(f.image);
        if (src) {
          const im = el("img");
          im.alt = "事件关键帧";
          im.src = src;
          strip.append(im);
        }
      });
      host.append(strip);
    }
  } catch (err) {
    if (token === detailSeq)
      host.replaceChildren(el("p", "error", err.message));
  }
}
$("eventDialog").addEventListener("close", () => {
  detailSeq++;
  $("eventDetail").replaceChildren();
});
function addMessage(role, text, interpreter = null) {
  const host = $("chatList"),
    entry = el("div", "bubble " + role);
  entry.append(
    el("small", "", role === "user" ? "你" : "任务助手"),
    el("p", "", text),
  );
  if (interpreter) {
    const details = el("details");
    const interrupted = ["cancelled", "interrupted"].includes(interpreter.mode);
    const executed = interpreter.executed === true;
    const where = interrupted ? "模型解析已中断" : executed ? "本次已调用模型" : "本次未执行模型";
    const provenance = [where, interpreter.model].filter(Boolean);
    details.append(el("summary", "", "查看任务解析"), el("p", "", provenance.join(" · ")));
    if (interpreter.routing_source === "validated_user_request")
      details.append(el("p", "", "检测规则按您明确提交的原始条件校验建立；模型原始建议保留在下方。"));
    if (executed) {
      if (interpreter.proposed_tool) details.append(el("p", "", "工具 · " + interpreter.proposed_tool));
      if (Number.isFinite(interpreter.inference_ms))
        details.append(el("p", "", "推理耗时 · " + interpreter.inference_ms.toLocaleString("zh-CN") + " 毫秒"));
      const raw = typeof interpreter.answer === "string" ? interpreter.answer :
        (Array.isArray(interpreter.outputs) ? interpreter.outputs.filter(value => typeof value === "string").join("\n") : "");
      if (raw.trim()) details.append(el("small", "", "模型原答"), el("p", "model-answer", raw));
    }
    if (interpreter.error) details.append(el("p", "", String(interpreter.error)));
    entry.append(details);
  }
  host.append(entry);
  while (host.children.length > 30) host.firstChild.remove();
  host.scrollTop = host.scrollHeight;
}
async function deploy(camera, command) {
  if (chatPending) return;
  if (!camera) {
    $("taskMessage").classList.add("error");
    $("taskMessage").textContent = "请先添加并选择摄像头。";
    return;
  }
  const text = command.trim();
  if (!text) {
    $("taskMessage").classList.add("error");
    $("taskMessage").textContent = "请填写任务指令。";
    return;
  }
  chatPending = true;
  $("taskMessage").textContent = "正在处理当前指令，完成后会在对话中显示结果。";
  $("taskMessage").classList.remove("error");
  $("taskForm").setAttribute("aria-busy", "true");
  $("submitTask").disabled = true;
  $("submitTask").textContent = "正在解析…";
  taskSignature = "";
  renderTasks();
  addMessage("user", text);
  try {
    const result = await call("/api/task", { camera_id: camera.id, text, ...(taskZone?{zone:taskZone}:{}) });
    addMessage(
      "assistant",
      result.reply || (result.task ? "任务已部署。" : "请核对指令。"),
      result.interpretation,
    );

    await refresh();
  } catch (err) {
    addMessage("assistant", "设备未完成本次操作：" + err.message);
  } finally {
    chatPending = false;
    $("submitTask").disabled = false;
    $("submitTask").textContent = "创建任务";
    $("taskForm").removeAttribute("aria-busy");
    $("taskMessage").textContent = "";
    taskSignature = "";
    renderTasks();
  }
}
function renderTasks() {
  const name = state.language?.model;
  const description = state.language?.description;
  $("taskAgentModel").hidden = typeof name !== "string" || !name.trim();
  $("taskAgentModel").textContent = "设备本地处理";
  $("taskAgentModel").title = typeof name === "string" ? name : "";
  $("taskAgentDescription").hidden = false;
  $("taskAgentDescription").textContent = "选择摄像头，说明要关注的目标、区域和持续时间，创建后在下方查看运行状态。";
  const limit = state.capacity?.tasks || 4;
  const enabled = state.tasks.filter(isActive).length;
  $("taskCapacity").textContent = "已启用 " + enabled + " / " + limit;
  const sig = JSON.stringify([state.tasks.map(t=>({...t,execution:t.execution?{loaded:t.execution.loaded,state:t.execution.state,error:t.execution.error}:null})), limit, [...pendingTasks]]);
  if (sig === taskSignature) return;
  taskSignature = sig;
  const box = $("taskStatus");
  box.replaceChildren();
  if (!state.tasks.length) return empty(box, "尚未创建检测任务。");
  for (const t of state.tasks) {
    const active = isActive(t),
      cid = String(t.camera_id);
    const row = el("article", "task-box"),
      top = el("div", "task-kv");
    let badge = "已暂停";
    if (active) {
      badge =
        t.detection_enabled === false
          ? "事件检测已关闭"
          : t.status === "waiting"
            ? "等待摄像头"
            : t.plan?.version===2 ? ({starting:"准备检测",recovering:"正在恢复观察，避免重复提醒",observing:"正在观察",watching:"正在检测",tracking:"正在积累证据",establishing_baseline:"正在建立初始状态",triggered:"已触发提醒",uncertain:"证据不足，继续观察"}[t.execution?.state] || "准备检测") : "正在检测";
    }
    top.append(
      el("strong", "", t.camera_name || selectedCamera(cid)?.name || cid),
      chip(badge, active && t.detection_enabled !== false && t.status!=="waiting" && (t.plan?.version!==2 || (t.execution?.loaded===true && t.execution?.state!=="uncertain"))),
    );
    const scenario = t.plan?.condition || t.scenario_name || t.display_name || t.description ||
      (t.scenario === "parcel_delivery_clue" ? "人拿箱子 · 送件线索" : "视觉检测任务");
    row.append(top, el("p", "", scenario));
    if (t.plan?.version===2) {
      const full=JSON.stringify(t.plan.zone)===JSON.stringify([[0,0],[1,0],[1,1],[0,1]]);
      row.append(el("p","task-rule-note",[full?"整个画面":"已圈选区域",t.plan.duration_seconds?"持续 "+t.plan.duration_seconds+" 秒":"至少两次独立观察","同一目标持续出现只提醒一次"].join(" · ")));
      if (t.plan.kind==="delivery_arrival") row.append(el("p","task-rule-note","以人物携带纸箱或快递袋为线索，不能确认快递员身份或完成交付。"));
      if (t.plan.kind==="object_removed") row.append(el("p","task-rule-note","选区内的目标物品全部消失后提醒，建议只圈选需要关注的物品位置。"));
      if (t.execution?.error) row.append(el("p","task-rule-note",t.execution.error));
    } else if (t.plan?.negative_condition) row.append(el("p", "task-original", "对照画面 · " + t.plan.negative_condition));
    if (t.instruction && t.instruction !== scenario) row.append(el("p", "task-original", t.instruction));
    const actions = el("div", "task-actions");
    const toggle = button("启用任务", "toggle-control task-toggle", () =>
      taskAction(cid, "/api/task/toggle", { active: !active }),
    );
    toggle.setAttribute("aria-pressed", String(active));
    toggle.title = active ? "暂停本任务" : "启用本任务";
    const remove = button("删除", "danger-link", () => {
      $("confirmDelete").dataset.camera = cid;
      $("deletePrompt").textContent =
        "删除“" + (t.camera_name || cid) + "”的检测任务“" + scenario + "”？";
      $("deleteDialog").showModal();
    });
    toggle.disabled = remove.disabled = pendingTasks.has(cid);
    if (!active && enabled >= limit) {
      toggle.disabled = true;
      toggle.title = "已达到并行任务上限";
    }
    actions.append(toggle, remove);
    row.append(actions);
    box.append(row);
  }
}
async function taskAction(cid, route, body) {
  if (pendingTasks.has(cid)) return;
  pendingTasks.add(cid);
  renderTasks();
  try {
    const result = await call(route, { camera_id: cid, ...body });
    toast(result.reply || "任务已更新");
    await refresh();
  } catch (err) {
    toast(err.message);
  } finally {
    pendingTasks.delete(cid);
    renderTasks();
  }
}
$("confirmDelete").onclick = () => {
  const cid = $("confirmDelete").dataset.camera;
  $("deleteDialog").close();
  taskAction(cid, "/api/task/delete", {});
};
$("taskForm").onsubmit = (e) => {
  e.preventDefault();
  deploy(selectedCamera($("taskCamera").value), $("taskText").value);
};
$("fillExample").onclick = () => {
  $("taskText").value = exampleInstruction;
  $("taskText").focus();
};
$("taskTemplates").addEventListener("click",e=>{
  const button=e.target.closest("[data-task-example]");
  if(button){$("taskText").value=button.dataset.taskExample;$("taskText").focus();}
});
let taskZone=null,regionStart=null;
function clearTaskRegion(){taskZone=null;regionStart=null;$("taskRegionBox").hidden=true;$("taskRegionLabel").textContent="整个画面";}
function refreshTaskRegion(){
  const camera=selectedCamera($("taskCamera").value),image=$("taskRegionImage");
  if(!camera||!sameOrigin(camera.preview_url)){$("taskRegionMessage").textContent="请先选择有实时画面的摄像头。";image.removeAttribute("src");return;}
  $("taskRegionMessage").textContent="正在读取画面…";
  image.onload=()=>{$("taskRegionMessage").textContent="";};
  image.onerror=()=>{$("taskRegionMessage").textContent="暂时无法获取画面，请确认摄像头在线后刷新。";};
  image.src=sameOrigin(camera.preview_url)+"?t="+Date.now();
}
$("taskRegion").addEventListener("toggle",()=>{if($("taskRegion").open)refreshTaskRegion();});
$("taskRegionRefresh").onclick=refreshTaskRegion;
$("taskRegionClear").onclick=clearTaskRegion;
$("taskCamera").addEventListener("change",()=>{clearTaskRegion();if($("taskRegion").open)refreshTaskRegion();});
function regionPoint(e){const r=$("taskRegionFrame").getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))];}
$("taskRegionFrame").addEventListener("pointerdown",e=>{
  if(!$("taskRegionImage").naturalWidth)return;
  regionStart=regionPoint(e);$("taskRegionFrame").setPointerCapture(e.pointerId);e.preventDefault();
});
$("taskRegionFrame").addEventListener("pointermove",e=>{
  if(!regionStart)return;
  const p=regionPoint(e),x=Math.min(regionStart[0],p[0]),y=Math.min(regionStart[1],p[1]),w=Math.abs(p[0]-regionStart[0]),h=Math.abs(p[1]-regionStart[1]);
  const box=$("taskRegionBox");box.hidden=false;Object.assign(box.style,{left:x*100+"%",top:y*100+"%",width:w*100+"%",height:h*100+"%"});
  taskZone=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]];
});
$("taskRegionFrame").addEventListener("pointerup",()=>{
  regionStart=null;
  if(!taskZone || (taskZone[1][0]-taskZone[0][0])*(taskZone[2][1]-taskZone[1][1])<.0025)clearTaskRegion();
  else $("taskRegionLabel").textContent="已圈选区域";
});
$("taskRegionFrame").addEventListener("pointercancel",clearTaskRegion);
const logTypes = {
  frame: "逐帧检测",
  event: "事件",
  query: "检索",
  task: "任务",
  camera: "摄像头",
  rule: "任务证据",
  index: "索引",
};
function logSummary(item) {
  const d = item.detail || {};
  if (item.kind === "frame") {
    const info = [];
    if (Number.isFinite(d.offset))
      info.push("视频 " + d.offset.toFixed(2) + " 秒");
    if (Number.isFinite(d.motion))
      info.push("变化面积 " + (d.motion * 100).toFixed(1) + "%");
    if (Number.isFinite(d.scores?.positive))
      info.push("正向相似度 " + d.scores.positive.toFixed(3));
    if (Number.isFinite(d.scores?.margin))
      info.push("领先反证 " + d.scores.margin.toFixed(3));
    return info.join(" · ");
  }
  if (item.kind === "query" && Number.isInteger(d.hits)) {
    return [
      d.text,
      "候选 " + d.candidates + " 条",
      "返回 " + d.hits + " 条",
      d.ms + " ms",
    ]
      .filter(Boolean)
      .join(" · ");
  }
  if (item.kind === "event" && d.event_id) {
    return (
      "事件 #" + d.event_id + (d.frames ? " · " + d.frames + " 张证据图" : "")
    );
  }
  return "";
}
let logRequest = null;
let logFollowing = true;
let logInitialized = false;
let latestLog = 0;

function stopLogRequest() {
  logRequest?.abort();
  logRequest = null;
}
function followLogs(yes) {
  logFollowing = yes;
  $("logFollow").setAttribute("aria-pressed", String(yes));
  $("logFollow").title = yes ? "暂停跟随新日志" : "继续跟随新日志";
}
function logLine(item) {
  const hasDetail = item.detail && Object.keys(item.detail).length > 0;
  const entry = el(hasDetail ? "details" : "div", "log-line");
  const line = hasDetail ? el("summary") : entry;
  entry.dataset.id = String(item.id);
  line.append(
    el("time", "log-time", stamp(item.ts)),
    el("span", "log-kind", "[" + (logTypes[item.kind] || item.kind) + "]"),
  );
  if (item.camera_id)
    line.append(
      el(
        "span",
        "log-camera",
        selectedCamera(item.camera_id)?.name || item.camera_id,
      ),
    );
  line.append(el("span", "log-content", item.message));
  const summary = logSummary(item);
  if (summary) line.append(el("span", "log-data", summary));
  if (hasDetail)
    entry.append(
      line,
      el(
        "pre",
        "",
        typeof item.detail === "string"
          ? item.detail
          : JSON.stringify(item.detail, null, 2),
      ),
    );
  return entry;
}
function logNotice(text) {
  $("logMessage").textContent = text;
  $("logMessage").hidden = !text;
}
async function loadLogs(older = false) {
  const host = $("logRows");
  if (
    page !== "logs" ||
    document.hidden ||
    logRequest ||
    (!older && logInitialized && !logFollowing)
  )
    return;
  const control = new AbortController();
  logRequest = control;
  if (older) followLogs(false);
  try {
    do {
      const initial = !logInitialized;
      const params = new URLSearchParams({
        limit: initial || older ? "100" : "200",
      });
      const firstId = Number(host.firstElementChild?.dataset.id || 0);
      if (older && firstId) params.set("before", String(firstId));
      else if (!initial) params.set("after", String(latestLog));
      const result = await call("/api/logs?" + params, undefined, {
        signal: control.signal,
      });
      if (control.signal.aborted || page !== "logs") return;
      const rows = (result.items || [])
        .filter(
          (row) =>
            Number(row.id) > 0 &&
            (initial ||
              (older ? Number(row.id) < firstId : Number(row.id) > latestLog)),
        )
        .sort((a, b) => Number(a.id) - Number(b.id));
      logInitialized = true;
      if (rows.length) {
        const batch = document.createDocumentFragment();
        for (const row of rows) batch.append(logLine(row));
        if (older) {
          const oldHeight = host.scrollHeight;
          host.prepend(batch);
          host.scrollTop += host.scrollHeight - oldHeight;
        } else {
          host.append(batch);
          latestLog = Number(rows[rows.length - 1].id);
          while (host.children.length > 500) {
            host.firstElementChild.remove();
            $("moreLogs").hidden = false;
          }
          if (logFollowing) host.scrollTop = host.scrollHeight;
        }
      }
      if (initial || older) $("moreLogs").hidden = rows.length < 100;
      logNotice(host.children.length ? "" : "等待日志输出…");
      if (older || initial || rows.length < 200 || !logFollowing) break;
    } while (!control.signal.aborted && page === "logs" && !document.hidden);
  } catch (err) {
    if (!control.signal.aborted) logNotice(err.message);
  } finally {
    if (logRequest === control) logRequest = null;
  }
}
$("moreLogs").onclick = () => {
  stopLogRequest();
  loadLogs(true);
};
$("logFollow").onclick = () => {
  followLogs(!logFollowing);
  if (logFollowing) {
    const host = $("logRows");
    host.scrollTop = host.scrollHeight;
    loadLogs();
  } else stopLogRequest();
};
$("logRows").addEventListener("scroll", () => {
  const host = $("logRows");
  if (
    logFollowing &&
    page === "logs" &&
    host.scrollHeight - host.clientHeight - host.scrollTop > 30
  ) {
    followLogs(false);
    stopLogRequest();
  }
});
let alertHistorySession = 0;
let historyCursor = null;
let historyLoading = false;
const listedAlerts = new Set();

function historyMessage(message) {
  $("taskAlertsMessage").textContent = message;
  $("taskAlertsMessage").hidden = !message;
}

function mergeTaskAlerts(entries) {
  const list = $("taskAlertsList");
  for (const alert of entries) {
    if (listedAlerts.has(alert.alert_id)) continue;
    listedAlerts.add(alert.alert_id);
    const row = el("li");
    row.dataset.time = String(alert.time);
    row.dataset.id = String(alert.alert_id);
    const open = button("", "alert-row", () => showEvent({
      id: alert.event_id, matched_offset: alert.peak_offset,
    }));
    open.append(
      el("strong", "", eventAlertLabel(alert) || "检测告警"),
      el("time", "", stamp(alert.time)),
      el("small", "", alert.camera_name || selectedCamera(alert.camera_id)?.name || "摄像头"),
    );
    row.append(open);
    const newerThan = other => alert.time > Number(other.dataset.time) ||
      (alert.time === Number(other.dataset.time) && alert.alert_id > Number(other.dataset.id));
    if (!list.lastElementChild || !newerThan(list.lastElementChild)) {
      list.append(row);
    } else {
      let next = list.firstElementChild;
      while (next && !newerThan(next)) next = next.nextElementSibling;
      list.insertBefore(row, next);
    }
  }
  if (entries.length && $("taskAlertsMessage").textContent === "暂无告警") historyMessage("");
}

async function loadAlertHistory() {
  if (page !== "tasks" || historyLoading) return;
  historyLoading = true;
  const session = alertHistorySession, more = $("loadMoreAlerts");
  more.disabled = true;
  historyMessage(listedAlerts.size ? "" : "正在读取告警…");
  const params = new URLSearchParams({order: "time", limit: "20"});
  if (historyCursor) {
    params.set("before_time", historyCursor.time);
    params.set("before_id", historyCursor.alert_id);
  }
  try {
    const result = await call("/api/alerts?" + params.toString());
    if (session !== alertHistorySession) return;
    const entries = result.items;
    mergeTaskAlerts(entries);
    // The cursor belongs to the page read from SQLite. Live arrivals may be older.
    if (entries.length) historyCursor = entries[entries.length - 1];
    more.hidden = !result.has_more || !entries.length;
    more.textContent = "加载更早告警";
    historyMessage(listedAlerts.size ? "" : "暂无告警");
  } catch {
    if (session !== alertHistorySession) return;
    historyMessage("告警读取失败。");
    more.hidden = false;
    more.textContent = "重试";
  } finally {
    if (session === alertHistorySession) {
      historyLoading = false;
      more.disabled = false;
    }
  }
}

function resetAlertHistory() {
  ++alertHistorySession;
  historyLoading = false;
  historyCursor = null;
  listedAlerts.clear();
  $("taskAlertsList").replaceChildren();
  $("loadMoreAlerts").hidden = true;
  if (page === "tasks") {
    historyMessage("正在读取告警…");
    if (lastAlertId !== null) void loadAlertHistory();
  }
}
$("loadMoreAlerts").onclick = loadAlertHistory;

let lastAlertId = null;
const eventAlerts = [];
function renderAlerts() {
  $("eventAlerts").hidden = !eventAlerts.length;
  const item = eventAlerts[0];
  if (!item) return;
  $("alertTitle").textContent =
    (eventAlertLabel(item) || "检测告警") +
    (eventAlerts.length > 1 ? "（" + eventAlerts.length + " 条）" : "");
  $("alertText").textContent =
    (item.camera_name ||
      selectedCamera(item.camera_id)?.name ||
      item.camera_id) +
    " · " +
    stamp(item.time ?? item.ts);
}
async function updateAlerts() {
  const latest = Number(state.latest_alert_id);
  if (!Number.isSafeInteger(latest) || latest < 0) return;
  if (lastAlertId === null || latest < lastAlertId) {
    lastAlertId = latest;
    if (page === "tasks") resetAlertHistory();
    return;
  }
  while (lastAlertId < latest) {
    const reply = await call("/api/alerts?after_id=" + lastAlertId + "&limit=100");
    const entries = reply.items || [];
    if (!entries.length) break;
    if (page === "tasks") mergeTaskAlerts(entries);
    for (const alert of entries) {
      if (selectedCamera(alert.camera_id)) eventAlerts.push(alert);
    }
    const next = Number(entries[entries.length - 1].alert_id);
    if (next <= lastAlertId) break;
    lastAlertId = next;
    renderAlerts();
  }
}
$("viewAlert").onclick = () => {
  const item = eventAlerts.shift();
  renderAlerts();
  if (item) showEvent({id: item.event_id, matched_offset: item.peak_offset});
};
$("dismissAlert").onclick = () => {
  eventAlerts.shift();
  renderAlerts();
};
function refresh() {
  if (!pollRequest)
    pollRequest = refreshState().finally(() => {
      pollRequest = null;
    });
  return pollRequest;
}
function renderRegistry() {
  const dialog = $("deleteCameraDialog");
  if (dialog.open && !selectedCamera(dialog.dataset.camera)) dialog.close();
  renderTaskCameraSelect();
  renderCameras();
  renderTasks();
}
async function refreshState() {
  try {
    const s = await call("/api/status");
    state = {
      ...s,
      cameras: Array.isArray(s.cameras) ? s.cameras : [],
      tasks: Array.isArray(s.tasks) ? s.tasks : [],
      events: Array.isArray(s.events) ? s.events : [],
    };
    connected = true;
    $("startupNotice").hidden = !s.startup;
    $("startupNotice").textContent = s.startup?.message || "";
    if (!s.startup) await updateAlerts();
    $("deviceError").hidden = true;
    renderRegistry();
    renderEvents();
  } catch (err) {
    $("deviceError").hidden = false;
    $("deviceError").textContent = "设备连接中断，正在尝试重新连接。";
    if (!connected) {
      $("cameraCounts").textContent = "正在等待设备";
      empty($("cameraGrid"), "未连接到服务，请确认设备在线。");
    }
  }
}
document
  .querySelectorAll("[data-close]")
  .forEach((b) => (b.onclick = () => $(b.dataset.close).close()));
for (const dialog of document.querySelectorAll("dialog"))
  dialog.addEventListener("click", (e) => {
    if (
      e.target === dialog &&
      !(dialog.id === "cameraDialog" && setupBusy === "add") &&
      !(dialog.id === "deleteCameraDialog" && $("deleteCameraConfirm").disabled)
    ) {
      const r = dialog.getBoundingClientRect();
      if (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      )
        dialog.close();
    }
  });
const mediaPathInput = $("mediaPath");
let savedMediaPath = null, mediaPathEdited = false, savingSettings = false;
let selectedDirectoryId = null;
let settingsRequest = null, settingsTimer = null;

function settingsVisible() {
  return page === "settings" && !document.hidden;
}
function suspendSettings() {
  clearTimeout(settingsTimer);
  settingsRequest?.abort();
  settingsRequest = null;
}
function scheduleSettings() {
  clearTimeout(settingsTimer);
  if (settingsVisible() && !savingSettings) settingsTimer = setTimeout(loadSettings, 30000);
}
function capacityText(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "";
  const units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
  let u = 0, value = bytes;
  while (value >= 1024 && u < units.length - 1) { value /= 1024; u++; }
  return value.toLocaleString("zh-CN", {maximumFractionDigits: 2}) + " " + units[u];
}
function updateSettingsControls() {
  $("saveMediaPath").disabled = savingSettings || !mediaPathEdited;
  $("saveMediaPath").textContent = savingSettings ? "正在保存…" : "保存路径";
  mediaPathInput.readOnly = savingSettings;
  $("browseMediaPath").disabled = savingSettings;
  $("refreshStorage").disabled = savingSettings || Boolean(settingsRequest);
}
function applySettings(data, saved = false) {
  const storage = data.storage;
  if (!storage || typeof storage.media_path !== "string") throw Error("设备未返回存储设置");
  savedMediaPath = storage.media_path;
  $("releaseVersion").textContent = data.release?.version || "—";
  $("releaseProducer").textContent = data.release?.producer || "—";
  $("currentMediaPath").textContent = savedMediaPath;
  if (saved || !mediaPathEdited) {
    if (mediaPathInput.value !== savedMediaPath) mediaPathInput.value = savedMediaPath;
    mediaPathEdited = false;
    selectedDirectoryId = null;
  } else if (!selectedDirectoryId && mediaPathInput.value === savedMediaPath) {
    mediaPathEdited = false;
  }
  const total = capacityText(storage.total_bytes);
  $("storageFree").textContent = capacityText(storage.available_bytes) || "暂不可用";
  $("storageTotal").textContent = total ? "共 " + total : "";
  $("settingsLoadMessage").textContent = storage.available === false && typeof storage.error === "string" ? storage.error : "";
  updateSettingsControls();
}
async function loadSettings() {
  if (!settingsVisible() || settingsRequest || savingSettings) return;
  clearTimeout(settingsTimer);
  const control = new AbortController();
  settingsRequest = control;
  updateSettingsControls();
  try {
    const data = await call("/api/settings", undefined, {signal: control.signal});
    if (settingsRequest === control && settingsVisible()) applySettings(data);
  } catch (err) {
    if (settingsRequest === control && settingsVisible()) {
      $("settingsLoadMessage").textContent = "读取设置失败：" + err.message;
    }
  } finally {
    if (settingsRequest === control) {
      settingsRequest = null;
      updateSettingsControls();
      scheduleSettings();
    }
  }
}
mediaPathInput.addEventListener("input", () => {
  selectedDirectoryId = null;
  mediaPathEdited = mediaPathInput.value !== savedMediaPath;
  $("settingsSaveMessage").textContent = "";
  updateSettingsControls();
});
const directoryDialog = $("directoryDialog");
let directoryRequest = null, directoryListing = null, directoryRetry = null;

function directoryMessage(text, error = false) {
  $("directoryMessage").textContent = text;
  $("directoryMessage").classList.toggle("error", error);
}
function parentPath(path) {
  const clean = path.replace(/\/+$/, "");
  return clean ? clean.slice(0, clean.lastIndexOf("/")) || "/" : null;
}
async function browseDirectory(path, after = null) {
  if (!directoryDialog.open) return;
  directoryRequest?.abort();
  const control = new AbortController();
  directoryRequest = control;
  directoryRetry = null;
  const list = $("directoryList");
  const append = after !== null;
  if (!append) {
    directoryListing = null;
    list.replaceChildren();
    list.scrollTop = 0;
  }
  const up = $("directoryUp");
  up.dataset.path = directoryListing?.parent || parentPath(path) || "";
  up.disabled = !up.dataset.path;
  $("directoryPath").textContent = path;
  $("directorySaved").disabled = !savedMediaPath;
  $("chooseDirectory").disabled = true;
  $("directoryMore").hidden = true;
  $("directoryRetry").hidden = true;
  directoryMessage("正在读取文件夹…");
  try {
    const body = append ? {path, after} : {path};
    const data = await call("/api/settings/directories", body, {signal:control.signal});
    if (directoryRequest !== control || !directoryDialog.open) return;
    if (typeof data.path !== "string" || !data.path.startsWith("/") || !Array.isArray(data.directories)) {
      throw Error("设备未返回有效的目录列表");
    }
    if (data.selectable && !(typeof data.selection_id === "string" && data.selection_id)) {
      throw Error("设备未返回所选目录的标识，请重新读取");
    }
    const fragment = document.createDocumentFragment();
    for (const item of data.directories) {
      const row = el("li");
      const open = button(item.name, "directory-entry", () => browseDirectory(item.path));
      open.setAttribute("aria-label", "打开 " + item.name);
      row.append(open);
      fragment.append(row);
    }
    list.append(fragment);
    directoryListing = data;
    $("directoryPath").textContent = data.path;
    up.dataset.path = data.parent || "";
    up.disabled = !data.parent;
    $("directoryMore").hidden = !data.next_after;
    $("chooseDirectory").disabled = !data.selectable;
    const messages = [];
    if (!list.childElementCount) messages.push("此目录没有子目录。");
    if (!data.selectable) messages.push("此位置不可选作媒体目录。");
    directoryMessage(messages.join(" "));
  } catch (err) {
    if (directoryRequest !== control || !directoryDialog.open) return;
    directoryRetry = {path, after};
    $("directoryRetry").hidden = false;
    $("chooseDirectory").disabled = !directoryListing?.selectable;
    directoryMessage("读取文件夹失败：" + err.message, true);
  } finally {
    if (directoryRequest === control) directoryRequest = null;
  }
}
$("browseMediaPath").onclick = () => {
  directoryDialog.showModal();
  const draft = mediaPathInput.value.trimStart();
  browseDirectory(draft.startsWith("/") ? draft : savedMediaPath || "/");
};
$("directoryUp").onclick = () => browseDirectory($("directoryUp").dataset.path);
$("directoryRoot").onclick = () => browseDirectory("/");
$("directoryMounts").onclick = () => browseDirectory("/mnt");
$("directorySaved").onclick = () => browseDirectory(savedMediaPath || "/");
$("directoryMore").onclick = () => {
  if (directoryListing?.next_after) browseDirectory(directoryListing.path, directoryListing.next_after);
};
$("directoryRetry").onclick = () => {
  if (directoryRetry) browseDirectory(directoryRetry.path, directoryRetry.after);
};
$("chooseDirectory").onclick = () => {
  if (!directoryListing?.selectable || directoryRequest) return;
  mediaPathInput.value = directoryListing.path;
  selectedDirectoryId = directoryListing.selection_id;
  mediaPathEdited = true;
  $("settingsSaveMessage").textContent = "";
  updateSettingsControls();
  directoryDialog.close();
};
directoryDialog.addEventListener("close", () => {
  if (directoryDialog.open) return;
  directoryRequest?.abort();
  directoryRequest = null;
  directoryListing = null;
  directoryRetry = null;
});
$("refreshStorage").onclick = loadSettings;
$("storageForm").onsubmit = async (e) => {
  e.preventDefault();
  if (savingSettings || !mediaPathEdited) return;
  const path = selectedDirectoryId ? mediaPathInput.value : mediaPathInput.value.trim();
  const message = $("settingsSaveMessage");
  message.classList.add("error");
  if (!path.startsWith("/")) {
    message.textContent = "请输入以 / 开头的板端绝对路径。";
    mediaPathInput.focus();
    return;
  }
  suspendSettings();
  savingSettings = true;
  updateSettingsControls();
  message.textContent = "";
  try {
    const body = {media_path: path};
    if (selectedDirectoryId) body.selection_id = selectedDirectoryId;
    const data = await call("/api/settings", body);
    applySettings(data, true);
    message.classList.remove("error");
    message.textContent = "媒体保存路径已更新。";
  } catch (err) {
    message.textContent = "保存失败：" + err.message;
  } finally {
    savingSettings = false;
    updateSettingsControls();
    scheduleSettings();
  }
};
window.addEventListener("hashchange", choosePage);
document.addEventListener("visibilitychange", () => {
  syncLive();
  if (settingsVisible()) loadSettings();
  else suspendSettings();
  if (!document.hidden) {
    refresh();
    if (page === "search") void pollRanking(searchResult);
    if (page === "logs") loadLogs();
  } else {
    stopLogRequest();
    stopRankingPoll(searchResult);
  }
});
choosePage();
refresh();
setInterval(() => {
  if (!document.hidden) {
    refresh();
    if (page === "logs") loadLogs();
  }
}, 2200);
