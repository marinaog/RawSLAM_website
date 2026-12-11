/*
 * LDR vs HDR video comparison with live exposure, rendered with WebGL.
 *
 * Each scene is ONE H.264 video with two streams stacked vertically (perfect sync):
 *   top half    = render of the model trained on 8-bit LDR input (stored as-is)
 *   bottom half = render of the model trained on 16-bit linear HDR input, log2-encoded:
 *                 v = (log2(x) + S) / S,  x in [2^-S, 1]   (S = data-stops, default 12)
 * See website/tools/render_flythrough.py.
 *
 * Exposure and white balance follow exposure_postmodif.py / Fig. 1b of the paper: each render is
 * multiplied in the space it is stored in, out = clip(wb(stored) * k), with
 *   wb = (1 + 0.6 s, 1, 1 - 0.6 s)   (s in [-1, 1], as apply_white_balance)
 *   LDR: stored = 8-bit display-encoded value, shown as-is
 *   HDR: stored = decoded linear radiance; "Linear radiance" shows it without encoding (paper),
 *        "Display-encoded" applies x^(1/2.2) after the adjustment.
 */
(function () {
  "use strict";

  const VERT = `
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
  v_uv = vec2(0.5 * (a_pos.x + 1.0), 0.5 * (1.0 - a_pos.y));
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

  const FRAG = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_split;     // divider position in [0,1]
uniform float u_view;      // 0 split, 1 LDR only, 2 HDR only
uniform float u_linear;    // 1 = show HDR as linear radiance (no display encoding)
uniform float u_k;         // exposure multiplier
uniform vec3 u_wb;         // white-balance gains
uniform float u_stops;     // log encoding range of the HDR half
uniform float u_texel;     // 1 / texture height, to avoid sampling across the seam

vec3 enc(vec3 x) { return pow(clamp(x, 0.0, 1.0), vec3(1.0 / 2.2)); }

void main() {
  bool left = (u_view < 0.5) ? (v_uv.x < u_split) : (u_view < 1.5);
  vec3 col;
  if (left) {
    float ty = clamp(v_uv.y * 0.5, 0.0, 0.5 - u_texel);
    vec3 c = texture2D(u_tex, vec2(v_uv.x, ty)).rgb;
    col = clamp(c * u_wb * u_k, 0.0, 1.0);
  } else {
    float ty = clamp(0.5 + v_uv.y * 0.5, 0.5 + u_texel, 1.0);
    vec3 e = texture2D(u_tex, vec2(v_uv.x, ty)).rgb;
    vec3 lin = exp2(e * u_stops - u_stops) * u_wb * u_k;
    col = (u_linear > 0.5) ? clamp(lin, 0.0, 1.0) : enc(lin);
  }
  gl_FragColor = vec4(col, 1.0);
}`;

  const fmtK = (k) => (k >= 10 ? k.toFixed(1) : k.toFixed(2));
  const fmtEV = (ev) => (ev >= 0 ? "+" : "−") + Math.abs(ev).toFixed(1) + " EV";

  function compile(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  class VideoCompare {
    constructor(root) {
      this.root = root;
      this.viewer = root.querySelector(".viewer");
      this.canvas = this.viewer.querySelector("canvas");
      this.poster = this.viewer.querySelector("img.poster");
      this.divider = this.viewer.querySelector(".divider");
      this.tagL = this.viewer.querySelector(".tag.left");
      this.tagR = this.viewer.querySelector(".tag.right");
      this.msg = this.viewer.querySelector(".overlay-msg");
      this.playBtn = root.querySelector(".play-btn");
      this.expo = root.querySelector('[data-role="exposure"]');
      this.expoOut = root.querySelector('[data-role="exposure-readout"]');
      this.wb = root.querySelector('[data-role="wb"]');
      this.wbOut = root.querySelector('[data-role="wb-readout"]');
      this.sceneBtns = Array.from(root.querySelectorAll("[data-scene]"));
      this.viewBtns = Array.from(root.querySelectorAll("[data-view]"));
      this.modeBtns = Array.from(root.querySelectorAll("[data-hdrmode]"));

      const linBtn = root.querySelector('[data-hdrmode="linear"]');
      this.state = { split: 0.5, view: 0, linear: linBtn && linBtn.getAttribute("aria-pressed") === "true" ? 1 : 0, k: 1, wb: 0, stops: 12 };
      this.visible = false;
      this.userPaused = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      this.texReady = false;
      this.failed = false;

      this.video = document.createElement("video");
      Object.assign(this.video, { muted: true, loop: true, playsInline: true, preload: "auto" });
      this.video.setAttribute("muted", "");
      this.video.setAttribute("playsinline", "");

      if (!this.initGL()) return;
      this.bindUI();
      const first = this.sceneBtns.find((b) => b.getAttribute("aria-selected") === "true") || this.sceneBtns[0];
      this.loadScene(first);
      this.observe();
      this.setSplit(0.5);
      this.updatePlayBtn();
    }

    initGL() {
      const gl = this.canvas.getContext("webgl", { antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: false });
      if (!gl) { this.fail("WebGL is not available in this browser, so the interactive viewer cannot run."); return false; }
      this.gl = gl;
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(prog);
      gl.useProgram(prog);
      this.prog = prog;
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, "a_pos");
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      this.tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      this.u = {};
      ["u_split", "u_view", "u_linear", "u_k", "u_wb", "u_stops", "u_texel"].forEach((n) => (this.u[n] = gl.getUniformLocation(prog, n)));
      return true;
    }

    fail(text) {
      this.failed = true;
      if (this.msg) { this.msg.innerHTML = text; this.msg.classList.add("show"); }
      if (this.canvas) this.canvas.style.display = "none";
    }

    bindUI() {
      // divider dragging (pointer + keyboard)
      const setFromEvent = (e) => {
        const r = this.viewer.getBoundingClientRect();
        this.setSplit((e.clientX - r.left) / r.width);
      };
      this.viewer.addEventListener("pointerdown", (e) => {
        if (this.state.view !== 0) return;
        this.dragging = true;
        this.viewer.classList.add("dragging");
        this.viewer.setPointerCapture(e.pointerId);
        setFromEvent(e);
      });
      this.viewer.addEventListener("pointermove", (e) => { if (this.dragging) setFromEvent(e); });
      const end = () => { this.dragging = false; this.viewer.classList.remove("dragging"); };
      this.viewer.addEventListener("pointerup", end);
      this.viewer.addEventListener("pointercancel", end);
      this.viewer.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft") { this.setSplit(this.state.split - 0.05); e.preventDefault(); }
        if (e.key === "ArrowRight") { this.setSplit(this.state.split + 0.05); e.preventDefault(); }
        if (e.key === " ") { this.togglePlay(); e.preventDefault(); }
      });

      this.sceneBtns.forEach((b) => b.addEventListener("click", () => this.loadScene(b)));
      this.viewBtns.forEach((b) => b.addEventListener("click", () => {
        this.state.view = { split: 0, ldr: 1, hdr: 2 }[b.dataset.view];
        this.viewBtns.forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
        this.divider.style.display = this.state.view === 0 ? "" : "none";
        this.tagL.style.opacity = this.state.view === 2 ? "0" : "1";
        this.tagR.style.opacity = this.state.view === 1 ? "0" : "1";
        this.draw();
      }));
      const setTag = () => {
        this.tagR.innerHTML = this.state.linear
          ? 'HDR<span class="tag-extra"> · linear radiance</span>'
          : 'HDR<span class="tag-extra"> pipeline · 16-bit linear input</span>';
      };
      this.modeBtns.forEach((b) => b.addEventListener("click", () => {
        this.state.linear = b.dataset.hdrmode === "linear" ? 1 : 0;
        this.modeBtns.forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
        setTag();
        this.draw();
      }));
      setTag();

      const onExpo = () => {
        const ev = parseFloat(this.expo.value);
        this.state.k = Math.pow(2, ev);
        if (this.expoOut) this.expoOut.textContent = "×" + fmtK(this.state.k) + "  (" + fmtEV(ev) + ")";
        this.draw();
      };
      this.expo.addEventListener("input", onExpo);
      this.root.querySelectorAll("[data-k]").forEach((b) => b.addEventListener("click", () => {
        this.expo.value = String(Math.log2(parseFloat(b.dataset.k)));
        onExpo();
      }));
      onExpo();

      const onWB = () => {
        const v = this.wb ? parseFloat(this.wb.value) : 0;
        this.state.wb = v;
        if (this.wbOut) this.wbOut.textContent = Math.abs(v) < 0.005 ? "Neutral" : (v < 0 ? "Cool " : "Warm ") + Math.abs(v).toFixed(2);
        this.draw();
      };
      if (this.wb) this.wb.addEventListener("input", onWB);
      onWB();
      const reset = this.root.querySelector('[data-role="reset"]');
      if (reset) reset.addEventListener("click", () => {
        this.expo.value = "0";
        if (this.wb) this.wb.value = "0";
        onExpo();
        onWB();
      });

      if (this.playBtn) this.playBtn.addEventListener("click", () => this.togglePlay());
      window.addEventListener("resize", () => this.resize());
    }

    observe() {
      if (!("IntersectionObserver" in window)) { this.visible = true; this.maybePlay(); return; }
      new IntersectionObserver((entries) => {
        this.visible = entries[0].isIntersecting;
        if (this.visible) this.maybePlay(); else this.video.pause();
      }, { threshold: 0.15 }).observe(this.viewer);
    }

    loadScene(btn) {
      this.sceneBtns.forEach((o) => o.setAttribute("aria-selected", String(o === btn)));
      this.state.stops = parseFloat(btn.dataset.stops || "12");
      this.texReady = false;
      if (this.poster && btn.dataset.poster) { this.poster.src = btn.dataset.poster; this.poster.style.display = ""; }
      // H.264 MP4 where supported; VP9 WebM for browsers built without H.264 (some Linux Chromium).
      const h264 = this.video.canPlayType('video/mp4; codecs="avc1.640028"');
      const vp9 = this.video.canPlayType('video/webm; codecs="vp9"');
      this.video.src = !h264 && vp9 && btn.dataset.srcWebm ? btn.dataset.srcWebm : btn.dataset.src;
      this.video.load();
      const caption = this.root.querySelector('[data-role="scene-caption"]');
      if (caption) caption.innerHTML = btn.dataset.caption || "";
      this.video.addEventListener("loadeddata", () => { this.upload(); this.draw(); }, { once: true });
      this.maybePlay();
      if (!this.loopStarted) { this.loopStarted = true; this.loop(); }
    }

    maybePlay() {
      if (this.userPaused || !this.visible || this.failed) return;
      const p = this.video.play();
      if (p && p.catch) p.catch(() => { this.userPaused = true; this.updatePlayBtn(); });
    }

    togglePlay() {
      this.userPaused = !this.userPaused;
      if (this.userPaused) this.video.pause(); else this.maybePlay();
      this.updatePlayBtn();
    }

    updatePlayBtn() {
      if (!this.playBtn) return;
      this.playBtn.classList.toggle("paused", this.userPaused);
      this.playBtn.setAttribute("aria-label", this.userPaused ? "Play" : "Pause");
    }

    setSplit(x) {
      this.state.split = Math.min(1, Math.max(0, x));
      this.divider.style.left = (this.state.split * 100).toFixed(3) + "%";
      this.draw();
    }

    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(this.canvas.clientWidth * dpr);
      const h = Math.round(this.canvas.clientHeight * dpr);
      if (w && h && (this.canvas.width !== w || this.canvas.height !== h)) {
        this.canvas.width = w;
        this.canvas.height = h;
        this.draw();
      }
    }

    upload() {
      if (this.failed || this.video.readyState < 2) return;
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      try {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, this.video);
      } catch (e) {
        this.fail("Your browser blocked access to the video pixels (this happens when the page is opened " +
          "directly from disk). Serve the folder over HTTP instead, e.g. <code>python -m http.server</code> " +
          "inside <code>website/</code>, or view the deployed GitHub Pages site.");
        return;
      }
      this.texH = this.video.videoHeight || 1440;
      if (!this.texReady) {
        this.texReady = true;
        if (this.poster) this.poster.style.display = "none";
      }
    }

    draw() {
      if (!this.gl || !this.texReady || this.failed) return;
      this.resize();
      const gl = this.gl, s = this.state;
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.uniform1f(this.u.u_split, s.split);
      gl.uniform1f(this.u.u_view, s.view);
      gl.uniform1f(this.u.u_linear, s.linear);
      gl.uniform1f(this.u.u_k, s.k);
      gl.uniform3f(this.u.u_wb, 1 + 0.6 * s.wb, 1, 1 - 0.6 * s.wb);
      gl.uniform1f(this.u.u_stops, s.stops);
      gl.uniform1f(this.u.u_texel, 1.0 / (this.texH || 1440));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    loop() {
      const v = this.video;
      const frame = () => { if (!this.failed && v.readyState >= 2) { this.upload(); this.draw(); } };
      if (typeof v.requestVideoFrameCallback === "function") {
        // Fires once per decoded frame while playing; one self-renewing chain.
        const onFrame = () => { frame(); if (!this.failed) v.requestVideoFrameCallback(onFrame); };
        v.requestVideoFrameCallback(onFrame);
      } else {
        let raf = 0;
        const tick = () => { raf = 0; frame(); if (!v.paused && this.visible) raf = requestAnimationFrame(tick); };
        const kick = () => { if (!raf) raf = requestAnimationFrame(tick); };
        v.addEventListener("play", kick);
        v.addEventListener("seeked", kick);
      }
    }
  }

  document.querySelectorAll(".vcompare").forEach((el) => {
    try { new VideoCompare(el); } catch (e) { console.error(e); }
  });
})();
