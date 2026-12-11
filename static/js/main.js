/* Shared page behaviour: theme, nav, links, copy buttons, lightbox, scroll spy, reveal. */
(function () {
  "use strict";

  // ---------------------------------------------------------------- theme
  const root = document.documentElement;
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
  };
  document.querySelectorAll(".theme-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      store.set("rawslam-theme", next);
    });
  });

  // ---------------------------------------------------------------- mobile nav
  const burger = document.querySelector(".hamburger");
  const links = document.querySelector(".nav-links");
  if (burger && links) {
    burger.addEventListener("click", () => {
      const open = links.classList.toggle("open");
      burger.setAttribute("aria-expanded", String(open));
    });
    links.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => links.classList.remove("open")));
  }

  // ---------------------------------------------------------------- project links
  const L = window.RAWSLAM_LINKS || {};
  document.querySelectorAll("[data-link]").forEach((el) => {
    const url = L[el.dataset.link];
    if (url) {
      el.href = url;
      if (/^https?:/.test(url)) { el.target = "_blank"; el.rel = "noopener"; }
    } else {
      el.removeAttribute("href");
      el.classList.add("is-soon");
      el.setAttribute("aria-disabled", "true");
      el.title = "Coming soon";
      if (el.classList.contains("btn") && !el.querySelector(".soon")) {
        const s = document.createElement("span");
        s.className = "soon";
        s.textContent = "soon";
        el.appendChild(s);
      }
    }
  });
  // Dataset scene cards: per-scene download page once the dataset link is set,
  // otherwise the download instructions on the getting-started page.
  document.querySelectorAll("[data-scene-dl]").forEach((el) => {
    if (!L.dataset) return;
    const tpl = window.RAWSLAM_SCENE_URL || "{dataset}/tree/main/{scene}";
    el.href = tpl.split("{dataset}").join(L.dataset.replace(/\/+$/, "")).split("{scene}").join(el.dataset.sceneDl);
    el.target = "_blank";
    el.rel = "noopener";
  });
  document.querySelectorAll("[data-hf-repo]").forEach((el) => {
    el.textContent = el.textContent.split("<org>/RawSLAM").join(window.RAWSLAM_HF_REPO || "<org>/RawSLAM");
  });
  document.querySelectorAll("[data-git-repo]").forEach((el) => {
    el.textContent = el.textContent.split("https://github.com/<org>/RawSLAM.git").join(window.RAWSLAM_GIT_REPO || "");
  });

  // ---------------------------------------------------------------- copy buttons
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = btn.closest(".code-block").querySelector("pre");
      const text = pre.innerText.replace(/\n$/, "");
      const label = btn.querySelector("span");
      try {
        await navigator.clipboard.writeText(text);
        if (label) label.textContent = "Copied";
      } catch (e) {
        const r = document.createRange();
        r.selectNodeContents(pre);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(r);
        if (label) label.textContent = "Press Ctrl+C";
      }
      setTimeout(() => { if (label) label.textContent = "Copy"; }, 1600);
    });
  });

  // ---------------------------------------------------------------- lightbox
  const lb = document.querySelector(".lightbox");
  if (lb) {
    const lbImg = lb.querySelector("img");
    document.querySelectorAll(".figure img").forEach((img) => {
      img.addEventListener("click", () => {
        lbImg.src = img.currentSrc || img.src;
        lbImg.alt = img.alt;
        lb.classList.add("open");
      });
    });
    const close = () => lb.classList.remove("open");
    lb.addEventListener("click", close);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  }

  // ---------------------------------------------------------------- simple tabs (docs page)
  document.querySelectorAll(".tabs").forEach((tabs) => {
    const btns = tabs.querySelectorAll('[role="tab"]');
    btns.forEach((b) => b.addEventListener("click", () => {
      btns.forEach((o) => {
        const sel = o === b;
        o.setAttribute("aria-selected", String(sel));
        const panel = tabs.querySelector("#" + o.getAttribute("aria-controls"));
        if (panel) panel.hidden = !sel;
      });
    }));
  });

  // ---------------------------------------------------------------- scroll spy
  const spyLinks = Array.from(document.querySelectorAll(".nav-links a[href^='#'], .toc a[href^='#']"));
  const targets = spyLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  if ("IntersectionObserver" in window && targets.length) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (!en.isIntersecting) return;
        spyLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + en.target.id));
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    targets.forEach((t) => io.observe(t));
  }

  // ---------------------------------------------------------------- reveal on scroll
  const reveal = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    const ro = new IntersectionObserver((entries) => {
      entries.forEach((en) => { if (en.isIntersecting) { en.target.classList.add("in"); ro.unobserve(en.target); } });
    }, { rootMargin: "0px 0px -8% 0px" });
    reveal.forEach((el) => ro.observe(el));
  } else {
    reveal.forEach((el) => el.classList.add("in"));
  }

  // ---------------------------------------------------------------- KaTeX
  window.addEventListener("load", () => {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }
  });
})();
