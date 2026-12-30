/* ==========================================================================
   Publication-Grade Blog Reading Experience Script
   - Rauno Ruler-Tick TOC Spine + Live % Telemetry & Scrollspy
   - Reader Appearance Popover (Aa: Font Size, Measure Width, Typeface, Zen Mode)
   - Gwern / Distill Footnote Hover Popover Cards & Smooth Same-Page Jumps
   - MathJax Display Equations Click-to-Copy Raw LaTeX Source
   - Terminal-Grade Code Header Bar (Language Label + Copy)
   - Lightbox, Giscus Lazy-Load & Shared Global ⌘K Integration
   ========================================================================== */
(function () {
  let prefs, tocObserver, commentsObserver, tocTimer;
  const scroller = () => document.querySelector("#center-content > .obsidian-document");

  async function copyText(button, text) {
    const original = button.dataset.label ||= button.textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied ✓";
    } catch {
      button.textContent = "请手动复制";
    }
    setTimeout(() => { button.textContent = original; }, 1500);
  }

  function initEnhancements() {
    clearTimeout(tocTimer);
    tocObserver?.disconnect();
    commentsObserver?.disconnect();
    document.querySelector("#readerPrefsPopover")?.classList.remove("open");
    document.querySelectorAll("#outline .blog-toc-active").forEach((el) => el.classList.remove("blog-toc-active"));
    const here = document.querySelector(".blog-article-masthead .meta-cat");
    const breadcrumb = document.querySelector(".blog-breadcrumbs a:not(.bc-brand)");
    if (here && breadcrumb) {
      breadcrumb.textContent = here.textContent;
      breadcrumb.href = here.href;
    }
    const current = document.querySelector(".blog-breadcrumbs .bc-current");
    const pageTitle = document.querySelector(".blog-article-title");
    if (pageTitle && current) current.textContent = pageTitle.textContent;
    const savedTheme = localStorage.getItem("theme");
    if (savedTheme === "dark" || savedTheme === "light") {
      document.body.classList.toggle("theme-dark", savedTheme === "dark");
      document.body.classList.toggle("theme-light", savedTheme === "light");
    }

    const docScroller = scroller();
    const sizer = document.querySelector(".markdown-preview-sizer");
    if (sizer && sizer.classList.contains("has-blog-masthead")) {
      const firstBodyH1 = sizer.querySelector(":scope > .el-h1");
      if (firstBodyH1 && firstBodyH1.textContent.trim() === pageTitle?.textContent.trim()) {
        firstBodyH1.classList.add("blog-dup-h1");
      }
    }

    // 1. Apply Persisted Reader Preferences & Inject "Aa" Control in Top Header
    const validFonts = ["songti-georgia", "pingfang-georgia", "wenkai-georgia", "wenkai-maple"];
    let initFont = localStorage.getItem("blog_font_preset") || "songti-georgia";
    if (!validFonts.includes(initFont)) initFont = "songti-georgia";

    prefs ??= {
      size: localStorage.getItem("reader_size") || "md",
      width: localStorage.getItem("reader_width") || "normal",
      font: initFont,
      zen: localStorage.getItem("reader_zen") === "1",
    };

    function applyPrefs() {
      document.body.classList.toggle("reader-font-sm", prefs.size === "sm");
      document.body.classList.toggle("reader-font-lg", prefs.size === "lg");
      document.body.classList.toggle("reader-wide", prefs.width === "wide");
      document.body.setAttribute("data-font", prefs.font);
      document.body.classList.toggle("reader-zen", prefs.zen);
      localStorage.setItem("reader_size", prefs.size);
      localStorage.setItem("reader_width", prefs.width);
      localStorage.setItem("blog_font_preset", prefs.font);
      localStorage.setItem("reader_zen", prefs.zen ? "1" : "0");
    }
    applyPrefs();

    const actionsWrap = document.querySelector(".blog-header-actions");
    if (actionsWrap && !document.getElementById("blogAaBtn")) {
      const aaBtn = document.createElement("button");
      aaBtn.id = "blogAaBtn";
      aaBtn.className = "blog-hdr-icon";
      aaBtn.title = "阅读排版偏好与专注模式 (快捷键 Z 切换专注)";
      aaBtn.textContent = "Aa";

      const pop = document.createElement("div");
      pop.className = "reader-prefs-popover";
      pop.id = "readerPrefsPopover";
      pop.innerHTML = `
        <div class="rp-row">
          <span class="rp-label">字号</span>
          <div class="rp-seg" data-pref="size">
            <button data-val="sm">紧凑</button>
            <button data-val="md">标准</button>
            <button data-val="lg">舒朗</button>
          </div>
        </div>
        <div class="rp-row">
          <span class="rp-label">版心宽度</span>
          <div class="rp-seg" data-pref="width">
            <button data-val="normal">标准</button>
            <button data-val="wide">宽屏</button>
          </div>
        </div>
        <div class="rp-row">
          <span class="rp-label">字体</span>
          <div class="rp-seg rp-grid-2" data-pref="font">
            <button data-val="songti-georgia">Georgia + 宋体</button>
            <button data-val="pingfang-georgia">Georgia + 苹方</button>
            <button data-val="wenkai-georgia">Georgia + 文楷</button>
            <button data-val="wenkai-maple">Maple + 文楷</button>
          </div>
        </div>
        <div class="rp-row">
          <span class="rp-label">侧栏</span>
          <div class="rp-seg" data-pref="zen">
            <button data-val="0">显示</button>
            <button data-val="1">专注 (Z)</button>
          </div>
        </div>
      `;

      const themeBtnRef = document.getElementById("blogNoteThemeBtn");
      actionsWrap.insertBefore(aaBtn, themeBtnRef);
      actionsWrap.appendChild(pop);

      function syncPopActive() {
        pop.querySelectorAll(".rp-seg").forEach((seg) => {
          const key = seg.getAttribute("data-pref");
          const curVal = key === "zen" ? (prefs.zen ? "1" : "0") : prefs[key];
          seg.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", b.getAttribute("data-val") === curVal);
          });
        });
        aaBtn.classList.toggle("active", pop.classList.contains("open"));
      }
      syncPopActive();

      aaBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        pop.classList.toggle("open");
        syncPopActive();
      });
      pop.addEventListener("click", (e) => {
        e.stopPropagation();
        const btn = e.target.closest("button[data-val]");
        if (!btn) return;
        const key = btn.parentElement.getAttribute("data-pref");
        const val = btn.getAttribute("data-val");
        if (key === "zen") prefs.zen = val === "1";
        else prefs[key] = val;
        applyPrefs();
        syncPopActive();
      });
      document.addEventListener("click", () => {
        if (pop.classList.contains("open")) {
          pop.classList.remove("open");
          syncPopActive();
        }
      });
    }

    // 2. Reading Progress Line Under Header + Spine Telemetry + Back-to-Top
    let bar = document.getElementById("blog-progress-bar");
    const navbar = document.getElementById("navbar");
    if (!bar && navbar) {
      bar = document.createElement("div");
      bar.id = "blog-progress-bar";
      navbar.appendChild(bar);
    }

    const graphTitleEl = document.querySelector(".graph-view-wrapper .feature-title");
    if (graphTitleEl) graphTitleEl.textContent = "关系图谱";
    const graphExpandBtn = document.querySelector(".graph-view-container .graph-expand");
    if (graphExpandBtn) graphExpandBtn.setAttribute("title", "展开图谱视图");
    const graphGlobalBtn = document.querySelector(".graph-view-container .graph-global");
    if (graphGlobalBtn) graphGlobalBtn.setAttribute("title", "切换局部 / 全局关系图谱");

    const featHeader = document.querySelector("#outline .feature-header");
    if (featHeader && !featHeader.querySelector(".spine-telemetry")) {
      const titleEl = featHeader.querySelector(".feature-title");
      if (titleEl) titleEl.textContent = "目录";
      const telemetryEl = document.createElement("span");
      telemetryEl.className = "spine-telemetry";
      telemetryEl.textContent = "0%";
      featHeader.appendChild(telemetryEl);
    }

    let topBtn = document.getElementById("blog-back-top");
    if (!topBtn) {
      topBtn = document.createElement("button");
      topBtn.id = "blog-back-top";
      topBtn.title = "回到顶部";
      topBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m18 15-6-6-6 6"/></svg>`;
      topBtn.addEventListener("click", () => {
        scroller()?.scrollTo({ top: 0, behavior: "auto" });
      });
      document.body.appendChild(topBtn);
    }

    if (docScroller) {
      const updateProgress = () => {
        const max = docScroller.scrollHeight - docScroller.clientHeight;
        const pct = max > 0 ? Math.min(100, Math.max(0, (docScroller.scrollTop / max) * 100)) : 0;
        const curBar = document.getElementById("blog-progress-bar");
        const curTel = document.querySelector("#outline .spine-telemetry");
        if (curBar) curBar.style.width = pct.toFixed(1) + "%";
        if (curTel) curTel.textContent = Math.round(pct) + "%";
        topBtn.classList.toggle("visible", docScroller.scrollTop > 360);
      };
      if (docScroller.dataset.scrollBound !== "1") {
        docScroller.dataset.scrollBound = "1";
        docScroller.addEventListener("scroll", updateProgress, { passive: true });
      }
      updateProgress();
    }

    // 3. Theme Toggle Sync (+ Giscus & Native WASM Graph live color sync)
    function syncNativeGraphColors() {
      const gr =
        window.ObsidianSite && ObsidianSite.graphView && ObsidianSite.graphView.graphRenderer;
      if (!gr || typeof gr.resampleColors !== "function") return false;
      try {
        gr.resampleColors();
        if (gr.worker && gr.colors) {
          gr.worker.postMessage({ type: "update_colors", colors: gr.colors });
        }
        return true;
      } catch (_) {
        return false;
      }
    }

    let graphSyncTries = 0;
    const graphSyncTimer = setInterval(() => {
      graphSyncTries += 1;
      if (syncNativeGraphColors() || graphSyncTries >= 25) {
        clearInterval(graphSyncTimer);
      }
    }, 220);

    function syncGiscusTheme(themeMode) {
      const box = document.getElementById("blog-comments");
      const frame = document.querySelector("iframe.giscus-frame");
      if (!box || !frame || !frame.contentWindow) return;
      const gTheme =
        themeMode === "dark"
          ? box.getAttribute("data-theme-dark") || "catppuccin_mocha"
          : box.getAttribute("data-theme-light") || "catppuccin_latte";
      frame.contentWindow.postMessage(
        { giscus: { setConfig: { theme: gTheme } } },
        "https://giscus.app",
      );
    }

    const themeBtn = document.getElementById("blogNoteThemeBtn");
    function syncHeaderThemeIcon() {
      const isDark = document.body.classList.contains("theme-dark");
      const sun = document.getElementById("noteIconSun");
      const moon = document.getElementById("noteIconMoon");
      if (sun) sun.style.display = isDark ? "block" : "none";
      if (moon) moon.style.display = isDark ? "none" : "block";
    }
    if (themeBtn) {
      if (themeBtn.dataset.themeBound !== "1") {
        themeBtn.dataset.themeBound = "1";
        themeBtn.addEventListener("click", () => {
          const isDark = document.body.classList.contains("theme-dark");
          const next = isDark ? "light" : "dark";
          localStorage.setItem("theme", next);
          document.body.classList.toggle("theme-dark", next === "dark");
          document.body.classList.toggle("theme-light", next === "light");
          const nativeInput = document.querySelector(".theme-toggle-input");
          if (nativeInput) {
            nativeInput.checked = next === "light";
            nativeInput.classList.toggle("is-checked", next === "light");
          }
          syncHeaderThemeIcon();
          syncGiscusTheme(next);
          setTimeout(syncNativeGraphColors, 30);
        });
      }
      syncHeaderThemeIcon();
    }

    // 4. Lazy-load Giscus Comments
    const commentBox = document.getElementById("blog-comments");
    if (commentBox && commentBox.getAttribute("data-configured") === "true") {

      const mountGiscus = () => {
        if (!commentBox.isConnected || commentBox.dataset.mounted) return;
        commentBox.dataset.mounted = "1";
        const isDark = document.body.classList.contains("theme-dark");
        const initTheme = isDark
          ? commentBox.getAttribute("data-theme-dark") || "catppuccin_mocha"
          : commentBox.getAttribute("data-theme-light") || "catppuccin_latte";
        const s = document.createElement("script");
        s.src = "https://giscus.app/client.js";
        s.async = true;
        s.crossOrigin = "anonymous";
        s.setAttribute("data-repo", commentBox.getAttribute("data-repo"));
        s.setAttribute("data-repo-id", commentBox.getAttribute("data-repo-id"));
        s.setAttribute("data-category", commentBox.getAttribute("data-category"));
        s.setAttribute("data-category-id", commentBox.getAttribute("data-category-id"));
        s.setAttribute("data-mapping", commentBox.getAttribute("data-mapping") || "specific");
        s.setAttribute("data-term", commentBox.getAttribute("data-term"));
        s.setAttribute("data-strict", commentBox.getAttribute("data-strict") || "0");
        s.setAttribute("data-reactions-enabled", commentBox.getAttribute("data-reactions") || "1");
        s.setAttribute("data-emit-metadata", "0");
        s.setAttribute("data-input-position", commentBox.getAttribute("data-input-pos") || "top");
        s.setAttribute("data-theme", initTheme);
        s.setAttribute("data-lang", commentBox.getAttribute("data-lang") || "zh-CN");
        const slot = document.getElementById("giscus-slot") || commentBox;
        slot.appendChild(s);
      };
      if ("IntersectionObserver" in window && docScroller) {
        const cObs = new IntersectionObserver(
          (entries) => {
            if (entries.some((e) => e.isIntersecting)) {
              mountGiscus();
              cObs.disconnect();
            }
          },
          { root: docScroller, rootMargin: "380px 0px" },
        );
        commentsObserver = cObs;
        cObs.observe(commentBox);
      } else {
        mountGiscus();
      }
    }

    // 5. Rauno Ruler-Tick TOC Scrollspy
    tocTimer = setTimeout(() => {
      if (docScroller?.isConnected && sizer && "IntersectionObserver" in window) {
        const headings = Array.from(sizer.querySelectorAll("h2[id], h3[id]"));
        const tocLinks = new Map();
        document.querySelectorAll("#outline a.tree-item-self[data-path^='#']").forEach((a) => {
          let id = a.getAttribute("data-path").slice(1);
          try { id = decodeURIComponent(id); } catch {}
          tocLinks.set(id, a);
        });

        if (headings.length && tocLinks.size) {
          const activate = (id) => {
            tocLinks.forEach((el, key) => el.classList.toggle("blog-toc-active", key === id));
          };
          activate(headings[0].id);
          const observer = new IntersectionObserver(
            (entries) => {
              const visible = entries.filter((e) => e.isIntersecting);
              if (visible.length > 0) activate(visible[0].target.id);
            },
            { root: docScroller, rootMargin: "-55px 0px -74% 0px", threshold: 0 },
          );
          tocObserver = observer;
          headings.forEach((h) => observer.observe(h));
        }
      }
    }, 40);

    // 6. Clean Trailing Legacy Navigation Line
    if (sizer) {
      sizer.querySelectorAll("p").forEach((p) => {
        const txt = p.textContent.trim();
        if (
          (txt.startsWith("|") || txt.startsWith("<")) &&
          txt.includes("|") &&
          p.querySelectorAll("a.internal-link").length >= 1 &&
          txt.length < 80
        ) {
          const prevEl = p.previousElementSibling;
          const nextEl = p.nextElementSibling;
          if (prevEl && prevEl.querySelector("hr")) prevEl.remove();
          if (nextEl && nextEl.querySelector("hr")) nextEl.remove();
          p.remove();
        }
      });
    }

    // 6b. Collapsible Callout Title Click Forwarding & Fold Control Tooltip
    document.querySelectorAll(".markdown-rendered .callout.is-collapsible").forEach((callout) => {
      const titleBar = callout.querySelector(":scope > .callout-title");
      const foldBtn = titleBar && titleBar.querySelector(":scope > .callout-fold");
      if (!titleBar || !foldBtn || titleBar.dataset.foldBound === "1") return;
      titleBar.dataset.foldBound = "1";
      foldBtn.setAttribute("title", "展开 / 折叠");
      titleBar.addEventListener("click", (e) => {
        if (e.target.closest("a") || e.target.closest(".callout-fold")) return;
        foldBtn.click();
      });
    });

    // 7. Terminal-Grade Code Block Topbar (Language Badge + Copy)
    document.querySelectorAll(".markdown-rendered pre:not(.frontmatter)").forEach((pre) => {
      if (pre.closest(".pseudocode-block") || pre.closest(".ps-root")) return;
      if (pre.querySelector(".blog-code-topbar")) return;
      const code = pre.querySelector("code");
      if (!code) return;
      pre.classList.add("has-code-bar");
      const langMatch = (code.className || "").match(/language-([a-zA-Z0-9_+-]+)/);
      const lang = langMatch ? langMatch[1] : "code";

      const barEl = document.createElement("div");
      barEl.className = "blog-code-topbar";
      barEl.innerHTML = `<span class="blog-code-lang">${lang}</span>`;

      const btn = document.createElement("button");
      btn.className = "blog-copy-btn";
      btn.textContent = "Copy";
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        copyText(btn, code.innerText);
      });
      barEl.appendChild(btn);
      pre.appendChild(barEl);
    });

    // 8. Interactive MathJax Equations — Click "TeX" to Copy Raw LaTeX Source
    document.querySelectorAll(".markdown-rendered .math.math-block").forEach((block) => {
      if (block.querySelector(".blog-tex-copy")) return;
      const mjxMath = block.querySelector("mjx-math[data-latex]");
      if (!mjxMath) return;
      const latex = mjxMath.getAttribute("data-latex");
      if (!latex) return;

      const btn = document.createElement("button");
      btn.className = "blog-tex-copy";
      btn.textContent = "TeX";
      btn.title = "点击复制该公式的 LaTeX 源码";
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        copyText(btn, latex.trim());
      });
      block.appendChild(btn);
    });

    // 9. Gwern / Distill Floating Footnote & Equation \ref Hover Popover
    function ensureHoverPopover(id, extraCls) {
      let el = document.getElementById(id);
      if (!el) {
        el = document.createElement("div");
        el.id = id;
        el.className = "blog-fn-popover" + (extraCls ? " " + extraCls : "");
        document.body.appendChild(el);
      }
      return el;
    }

    function positionPopoverNear(anchor, popEl) {
      const rect = anchor.getBoundingClientRect();
      const popRect = popEl.getBoundingClientRect();
      const maxRight = docScroller
        ? docScroller.getBoundingClientRect().right - 16
        : window.innerWidth - 16;
      let left = Math.min(maxRight - popRect.width, Math.max(16, rect.left - 24));
      let top = rect.top - popRect.height - 10;
      if (top < 60) top = rect.bottom + 10;
      popEl.style.left = `${left}px`;
      popEl.style.top = `${top}px`;
    }

    const fnLinks = document.querySelectorAll(".markdown-rendered a.footnote-link[href^='#']");
    if (fnLinks.length > 0) {
      const fnPop = ensureHoverPopover("blogFnPopover", "");
      fnLinks.forEach((a) => {
        if (a.dataset.fnBound === "1") return;
        a.dataset.fnBound = "1";
        const href = a.getAttribute("href") || "";
        if (href.startsWith("#fn-")) {
          a.addEventListener("mouseenter", () => {
            const targetId = decodeURIComponent(href.slice(1));
            const fnItem = document.getElementById(targetId);
            if (!fnItem) return;
            const clone = fnItem.cloneNode(true);
            clone.querySelectorAll(".footnote-backref").forEach((b) => b.remove());
            fnPop.innerHTML = clone.innerHTML;
            fnPop.classList.add("visible");
            positionPopoverNear(a, fnPop);
          });
          a.addEventListener("mouseleave", () => {
            fnPop.classList.remove("visible");
          });
        }
        a.addEventListener("click", (e) => {
          const targetId = decodeURIComponent(href.slice(1));
          const targetEl = document.getElementById(targetId);
          if (!targetEl) return;
          e.preventDefault();
          e.stopPropagation();
          fnPop.classList.remove("visible");
          targetEl.scrollIntoView({ behavior: "auto", block: "center" });
          targetEl.classList.remove("blog-target-flash");
          void targetEl.offsetWidth;
          targetEl.classList.add("blog-target-flash");
        });
      });
    }

    // 9b. Equation \ref{...} Click Smooth-Scroll + Hover Equation Preview
    const eqLinks = document.querySelectorAll(".markdown-rendered a.blog-eq-ref[data-eq-target]");
    if (eqLinks.length > 0) {
      const eqPop = ensureHoverPopover("blogEqPopover", "blog-eq-popover");
      eqLinks.forEach((a) => {
        if (a.dataset.eqBound === "1") return;
        a.dataset.eqBound = "1";
        const targetId = a.getAttribute("data-eq-target");

        a.addEventListener("mouseenter", () => {
          const eqEl = document.getElementById(targetId);
          if (!eqEl) return;
          eqPop.innerHTML = eqEl.outerHTML;
          eqPop.classList.add("visible");
          positionPopoverNear(a, eqPop);
        });

        a.addEventListener("mouseleave", () => {
          eqPop.classList.remove("visible");
        });

        a.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          eqPop.classList.remove("visible");
          const eqEl = document.getElementById(targetId);
          if (!eqEl) return;
          let parentCallout = eqEl.closest(".callout");
          while (parentCallout) {
            parentCallout.classList.remove("is-collapsed");
            const cc = parentCallout.querySelector(":scope > .callout-content");
            if (cc) cc.style.display = "";
            parentCallout = parentCallout.parentElement
              ? parentCallout.parentElement.closest(".callout")
              : null;
          }
          eqEl.scrollIntoView({ behavior: "auto", block: "center" });
          eqEl.classList.remove("blog-target-flash");
          void eqEl.offsetWidth;
          eqEl.classList.add("blog-target-flash");
        });
      });
    }

    // 10. Image & Excalidraw Click-to-Zoom Lightbox
    let lb = document.getElementById("blogLightbox");
    if (!lb) {
      lb = document.createElement("div");
      lb.id = "blogLightbox";
      lb.className = "blog-lightbox";
      lb.innerHTML = `<div class="blog-lightbox-inner" id="blogLightboxInner"></div>`;
      lb.addEventListener("click", () => lb.classList.remove("open"));
      document.body.appendChild(lb);
    }
    const lbInner = document.getElementById("blogLightboxInner");

    document.querySelectorAll(".markdown-rendered img:not(.svg-icon)").forEach((img) => {
      if (img.dataset.lbBound === "1") return;
      img.dataset.lbBound = "1";
      img.addEventListener("click", (e) => {
        e.stopPropagation();
        const cap = img.getAttribute("alt") || "";
        const showCap = cap && !/\.(png|jpg|jpeg|webp|svg|gif)$/i.test(cap);
        lbInner.replaceChildren(img.cloneNode());
        if (showCap) {
          const caption = document.createElement("div");
          caption.className = "blog-lightbox-cap";
          caption.textContent = cap;
          lbInner.append(caption);
        }
        lb.classList.add("open");
      });
    });

    document.querySelectorAll(".excalidraw-embedded-img").forEach((wrap) => {
      if (wrap.dataset.lbBound === "1") return;
      wrap.dataset.lbBound = "1";
      wrap.addEventListener("click", (e) => {
        e.stopPropagation();
        const svg = wrap.querySelector("svg");
        if (!svg) return;
        lbInner.innerHTML = "";
        const clone = svg.cloneNode(true);
        clone.style.filter = "none";
        lbInner.appendChild(clone);
        lb.classList.add("open");
      });
    });

    // Shared site search lives in assets/search.js; bind reader shortcuts once.
    if (!document.body.dataset.readerKeys) {
      document.body.dataset.readerKeys = "1";
      document.addEventListener("keydown", (e) => {
        if (e.isComposing || document.querySelector("dialog[open]")) return;
        if (e.key === "Escape") {
          lb.classList.remove("open");
          document.querySelector("#readerPrefsPopover")?.classList.remove("open");
        }
        if (
          e.key.toLowerCase() === "z" &&
          !e.metaKey &&
          !e.ctrlKey &&
          !e.altKey &&
          !e.target.closest("input, textarea, [contenteditable]")
        ) {
          prefs.zen = !document.body.classList.contains("reader-zen");
          applyPrefs();
        }
      });
    }
  }

  function attachSpaHook() {
    if (window.FilePreviewPopover?.prototype && !window.__blogFastPreviewPatched) {
      window.__blogFastPreviewPatched = true;
      window.FilePreviewPopover.prototype.startShowTimeout = function () {
        this.clearShowTimeout();
        this.showTimeout = window.setTimeout(() => this.show(), 160);
      };
      window.FilePreviewPopover.prototype.startRemoveTimeout = function () {
        this.clearRemoveTimeout();
        this.hoverTimeout = window.setTimeout(() => this.remove(), 140);
      };
    }
    if (
      window.ObsidianSite &&
      typeof ObsidianSite.onDocumentLoad === "function" &&
      !window.__blogSpaHooked
    ) {
      window.__blogSpaHooked = true;
      // Eliminate Webpage HTML Export's 2x200ms artificial sleep & fade flash on internal page switches
      ObsidianSite.showLoading = async function (_show, el = this.centerContentEl) {
        el?.classList.remove("hide");
        this.loadingEl?.classList.remove("show");
      };
      ObsidianSite.onDocumentLoad((doc) => {
        if (doc?.isMainDocument === false) return;
        requestAnimationFrame(initEnhancements);
      });
    }
  }

  function boot() {
    initEnhancements();
    attachSpaHook();
    setTimeout(attachSpaHook, 600);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
