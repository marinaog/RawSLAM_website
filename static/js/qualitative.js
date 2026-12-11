/*
 * Qualitative grid: one looping clip per scene (MonoGS | Ours LDR | Ours HDR | GT in a single
 * video, so the four panels stay in sync). Clips load and play only while on screen.
 * See website/tools/render_qualitative.py.
 */
(function () {
  "use strict";

  const rows = Array.from(document.querySelectorAll("#qualitative .qual-row"));
  if (!rows.length) return;

  const probe = document.createElement("video");
  const useWebm = !probe.canPlayType('video/mp4; codecs="avc1.640028"') && !!probe.canPlayType('video/webm; codecs="vp9"');
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  rows.forEach((row) => {
    const v = row.querySelector("video");
    row.userPaused = reduced;
    row.visible = false;
    row.classList.toggle("paused", row.userPaused);

    const load = () => {
      if (v.dataset.loaded) return;
      v.dataset.loaded = "1";
      v.src = useWebm && v.dataset.srcWebm ? v.dataset.srcWebm : v.dataset.src;
      v.preload = "auto";
    };
    row.update = () => {
      if (row.visible) load();
      if (row.visible && !row.userPaused) {
        const p = v.play();
        if (p && p.catch) p.catch(() => {});
      } else {
        v.pause();
      }
    };
    row.querySelector(".qual-video").addEventListener("click", () => {
      row.userPaused = !row.userPaused;
      row.classList.toggle("paused", row.userPaused);
      row.update();
    });
  });

  if (!("IntersectionObserver" in window)) {
    rows.forEach((r) => { r.visible = true; r.update(); });
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      const row = e.target;
      row.visible = e.isIntersecting;
      row.update();
    });
  }, { rootMargin: "200px 0px", threshold: 0 });
  rows.forEach((r) => io.observe(r));
})();
