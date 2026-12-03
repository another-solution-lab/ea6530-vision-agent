// Shared short HTTP reads keep an eight-camera grid within the browser's
// per-origin connection pool. Each video element owns its own MSE decoder.
(() => {
  "use strict";
  const players = new Map();
  const chunks = new Map();
  let timer = null;
  let fetching = false;
  const Media = window.MediaSource || window.ManagedMediaSource;

  function state(video, value, message = "") {
    if (video.dataset.liveState === value && video.dataset.liveMessage === message) return;
    video.dataset.liveState = value;
    video.dataset.liveMessage = message;
    video.dispatchEvent(new CustomEvent("live-state", { detail: {state: value, message} }));
  }

  async function request(path, binary) {
    const cancel = new AbortController();
    const timeout = setTimeout(() => cancel.abort(), 5500);
    try {
      const response = await fetch(path, {cache: "no-store", signal: cancel.signal});
      if (!response.ok) throw Error("视频分片暂不可用");
      return await (binary ? response.arrayBuffer() : response.json());
    } finally {
      clearTimeout(timeout);
    }
  }

  function readChunk(path) {
    // The tile and pop-out view may request exactly the same fragment. Retain
    // only in-flight reads so memory does not grow with viewing time or bitrate.
    if (!chunks.has(path)) {
      const pending = request(path, true).finally(() => chunks.delete(path));
      chunks.set(path, pending);
    }
    return chunks.get(path);
  }

  function waitEvent(target, name, signal, act) {
    return new Promise((resolve, reject) => {
      function clear() {
        clearTimeout(timeout);
        target.removeEventListener(name, success);
        target.removeEventListener("error", failure);
        signal.removeEventListener("abort", failure);
      }
      function success() { clear(); resolve(); }
      function failure() { clear(); reject(Error("直播解码器已重置")); }
      const timeout = setTimeout(failure, 6000);
      target.addEventListener(name, success, {once: true});
      target.addEventListener("error", failure, {once: true});
      signal.addEventListener("abort", failure, {once: true});
      if (signal.aborted) { failure(); return; }
      try { act(); } catch (e) { clear(); reject(e); }
    });
  }

  class Player {
    constructor(video, id) {
      this.video = video;
      this.id = id;
      this.controller = new AbortController();
      this.epoch = "";
      this.last = 0;
      this.pending = false;
      this.retry = 0;
      this.url = "";
      this.buffer = null;
      video.muted = true;
      video.playsInline = true;
      video.autoplay = true;
      video.disableRemotePlayback = true;
      this.onPlaying = () => state(video, "playing");
      video.addEventListener("playing", this.onPlaying);
      state(video, "connecting", "正在接入实时视频");
    }
    clear() {
      this.controller.abort();
      this.controller = new AbortController();
      this.epoch = "";
      this.last = 0;
      this.buffer = null;
      if (this.url) {
        this.video.pause();
        this.video.removeAttribute("src");
        this.video.load();
        URL.revokeObjectURL(this.url);
        this.url = "";
      }
    }
    dispose() {
      this.clear();
      this.video.removeEventListener("playing", this.onPlaying);
      delete this.video.dataset.liveState;
      delete this.video.dataset.liveMessage;
    }
    async open(meta) {
      this.clear();
      const signal = this.controller.signal;
      const media = new Media();
      this.url = URL.createObjectURL(media);
      this.epoch = meta.epoch;
      this.last = meta.key - 1;
      state(this.video, "connecting", "正在缓冲关键帧");
      await waitEvent(media, "sourceopen", signal, () => { this.video.src = this.url; });
      const buffer = media.addSourceBuffer(meta.mime);
      this.buffer = buffer;
      const init = await readChunk(this.prefix() + "init.mp4");
      await waitEvent(buffer, "updateend", signal, () => buffer.appendBuffer(init));
    }
    prefix() {
      return "/api/camera/" + encodeURIComponent(this.id) + "/live/" + encodeURIComponent(this.epoch) + "/";
    }
    chase() {
      const video = this.video;
      if (!video.buffered.length) return;
      const last = video.buffered.length - 1;
      const start = video.buffered.start(last), end = video.buffered.end(last);
      if (video.currentTime < start || end - video.currentTime > 2.5) {
        video.currentTime = Math.max(start, end - 0.7);
      }
      if (video.paused) video.play().catch(() => {});
      if (video.readyState >= 2 && !video.paused) state(video, "playing");
    }
    async update(meta) {
      if (this.pending || Date.now() < this.retry || document.hidden) return;
      if (!meta || !meta.ready || meta.closed || meta.age_s > 5) {
        state(this.video, this.epoch ? "reconnecting" : "connecting", "等待摄像头实时码流");
        return;
      }
      if (!Media || !Media.isTypeSupported(meta.mime)) {
        state(this.video, "unsupported", "浏览器不支持此视频编码，请使用 H.264 视频源");
        return;
      }
      this.pending = true;
      try {
        if (this.epoch !== meta.epoch || this.last < meta.first - 1 ||
            this.last > meta.latest || meta.key - this.last > 12 || this.video.error) {
          await this.open(meta);
        }
        const signal = this.controller.signal, buffer = this.buffer;
        // Yield to the rest of the grid after a bounded amount of catch-up.
        const stop = Math.min(meta.latest, this.last + 12);
        for (let next = this.last + 1; next <= stop; next++) {
          const bytes = await readChunk(this.prefix() + next + ".m4s");
          await waitEvent(buffer, "updateend", signal, () => buffer.appendBuffer(bytes));
          this.last = next;
          this.chase();
        }
        if (buffer.buffered.length) {
          const begin = buffer.buffered.start(0), keep = this.video.currentTime - 10;
          if (keep - begin > 8) {
            await waitEvent(buffer, "updateend", signal, () => buffer.remove(begin, keep));
          }
        }
      } catch (_) {
        if (players.get(this.video) === this) {
          this.clear();
          this.retry = Date.now() + 700;
          state(this.video, "reconnecting", "正在重新接入实时视频");
        }
      } finally {
        this.pending = false;
      }
    }
  }

  async function refresh() {
    if (fetching || !players.size || document.hidden) return;
    fetching = true;
    try {
      const result = await request("/api/live", false);
      const feeds = result.cameras || result;
      for (const p of players.values()) p.update(feeds[p.id]);
    } catch (_) {
      for (const p of players.values()) state(p.video, "reconnecting", "实时视频连接中断");
    } finally {
      fetching = false;
    }
  }

  function detach(video) {
    const p = players.get(video);
    if (p) { players.delete(video); p.dispose(); }
    if (!players.size) { clearInterval(timer); timer = null; }
  }

  window.LiveGrid = {
    attach(video, id) {
      if (players.get(video)?.id === id) return;
      detach(video);
      if (!id) return;
      players.set(video, new Player(video, id));
      if (!timer) timer = setInterval(refresh, 320);
      refresh();
    },
    detach,
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { for (const p of players.values()) p.clear(); }
    else refresh();
  });
  window.addEventListener("pagehide", () => { for (const p of players.values()) p.clear(); });
})();
