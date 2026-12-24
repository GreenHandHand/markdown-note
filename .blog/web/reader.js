const el = (id) => document.getElementById(id);
const page = document.documentElement;
const menu = el("fonts");
const sidebar = document.querySelector(".reader-toc");
const tocSection = el("tocHeader");
const tocList = el("tocList");
const telemetryEl = el("spineTelemetry");
const backTopBtn = el("blog-back-top");
const links = [...(tocList?.querySelectorAll("a") || [])];
if (!links.length && tocSection) tocSection.hidden = true;
const headings = links.map((l) => el(decodeURIComponent(l.hash.slice(1))));
const bar = document.querySelector("progress");
let activeIndex = -1;

/* 1. Theme Icons & Segmented Reader Preferences (Aa) */
function syncThemeIcons() {
  const isDark = page.dataset.theme === "dark";
  const sun = el("noteIconSun");
  const moon = el("noteIconMoon");
  if (sun) sun.style.display = isDark ? "block" : "none";
  if (moon) moon.style.display = isDark ? "none" : "block";
}
syncThemeIcons();

function syncPrefsUI() {
  const state = {
    size: localStorage.getItem("reader_size") || "md",
    width: localStorage.getItem("reader_width") || "normal",
    font: page.dataset.font || localStorage.getItem("blog_font_preset") || "songti-georgia",
    zen: localStorage.getItem("reader_zen") === "1" ? "1" : "0",
  };
  page.dataset.size = state.size;
  page.dataset.width = state.width;
  page.dataset.font = state.font;
  page.classList.toggle("focus", state.zen === "1");

  menu?.querySelectorAll(".rp-seg").forEach((seg) => {
    const key = seg.dataset.pref;
    const cur = state[key];
    seg.querySelectorAll("button[data-val]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.val === cur);
    });
  });
  el("preferences")?.classList.toggle("active", menu?.classList.contains("open"));
}

function toggleFocusMode() {
  localStorage.setItem("reader_zen", page.classList.contains("focus") ? "0" : "1");
  syncPrefsUI();
  resetTracking();
}

el("preferences")?.addEventListener("click", (e) => {
  e.stopPropagation();
  menu.classList.toggle("open");
  syncPrefsUI();
});

menu?.addEventListener("click", (e) => {
  e.stopPropagation();
  const btn = e.target.closest("button[data-val]");
  if (!btn) return;
  const key = btn.parentElement.dataset.pref;
  const val = btn.dataset.val;
  if (key === "size") localStorage.setItem("reader_size", val);
  else if (key === "width") localStorage.setItem("reader_width", val);
  else if (key === "font") localStorage.setItem("blog_font_preset", val);
  else if (key === "zen") localStorage.setItem("reader_zen", val);
  syncPrefsUI();
  resetTracking();
});

/* 2. Scroll Progress, TOC Spine Telemetry & Scrollspy */
function track() {
  const ratio = Math.min(1, Math.max(0, scrollY / Math.max(1, page.scrollHeight - innerHeight)));
  if (bar) bar.value = ratio;
  if (telemetryEl) telemetryEl.textContent = `${Math.round(ratio * 100)}%`;
  backTopBtn?.classList.toggle("visible", scrollY > 360);

  const current = headings.findLastIndex(
    (h) => h?.getClientRects().length && h.getBoundingClientRect().top <= 125,
  );
  if (current === activeIndex) return;
  links[activeIndex]?.classList.remove("active");
  activeIndex = current;
  const link = links[current];
  if (!link) return;
  link.classList.add("active");
  if (innerWidth <= 920 || !tocList?.offsetHeight) return;
  const item = link.getBoundingClientRect();
  const box = tocList.getBoundingClientRect();
  if (item.top < box.top || item.bottom > box.bottom) {
    tocList.scrollTop += item.top - box.top - (box.height - item.height) / 2;
  }
}

function flashTarget(node) {
  node.classList.remove("blog-target-flash");
  void node.offsetWidth;
  node.classList.add("blog-target-flash");
}

function openParentCallouts(node) {
  for (let p = node; p; p = p.parentElement) {
    if (p.tagName === "DETAILS") p.open = true;
  }
}

function reveal() {
  if (!location.hash) return;
  let target;
  try {
    target = el(decodeURIComponent(location.hash.slice(1)));
  } catch {
    return;
  }
  if (!target) return;
  openParentCallouts(target);
  target.scrollIntoView({ block: "center" });
  flashTarget(target);
}

function resetTracking() {
  links[activeIndex]?.classList.remove("active");
  activeIndex = -1;
  track();
}

window.addEventListener("hashchange", reveal);
window.addEventListener("scroll", track, { passive: true });
window.addEventListener("resize", resetTracking);
document.addEventListener("toggle", resetTracking, true);
document.fonts.ready.then(resetTracking);
backTopBtn?.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));

syncPrefsUI();
reveal();

/* 3. Clean Trailing Legacy Chapter Navigation Line & Static Callout Guard */
for (const p of document.querySelectorAll(".prose > p")) {
  const txt = p.textContent.trim();
  if (
    (txt.startsWith("|") || txt.startsWith("<")) &&
    txt.includes("|") &&
    p.querySelectorAll("a").length >= 1 &&
    txt.length < 90
  ) {
    if (p.previousElementSibling?.tagName === "HR") p.previousElementSibling.remove();
    if (p.nextElementSibling?.tagName === "HR") p.nextElementSibling.remove();
    p.remove();
  }
}

for (const callout of document.querySelectorAll(".prose details.callout")) {
  const summary = callout.querySelector(":scope > summary");
  if (summary && !summary.querySelector(":scope > .callout-fold")) {
    summary.addEventListener("click", (e) => {
      if (!e.target.closest("a")) e.preventDefault();
    });
  }
}

for (const table of document.querySelectorAll(".prose table")) {
  if (!table.parentElement.classList.contains("table-wrap")) {
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    table.before(wrap);
    wrap.append(table);
  }
}

/* 4. Terminal-Grade Code Block Topbar & Whisper-Quiet TeX Copy */
async function copyText(value, button, idleLabel, doneLabel = "Copied ✓") {
  try {
    await navigator.clipboard.writeText(value);
    button.textContent = doneLabel;
    setTimeout(() => {
      button.textContent = idleLabel;
    }, 1400);
  } catch {
    button.title = "请手动选择并复制";
  }
}

for (const pre of document.querySelectorAll(".prose pre")) {
  const code = pre.querySelector(":scope > code");
  if (!code) continue;
  pre.classList.add("has-code-bar");
  const langMatch = (code.className || "").match(/language-([a-zA-Z0-9_+-]+)/);
  const lang = langMatch ? langMatch[1] : "code";

  const topbar = document.createElement("div");
  topbar.className = "blog-code-topbar";
  const badge = document.createElement("span");
  badge.className = "blog-code-lang";
  badge.textContent = lang;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "blog-copy-btn";
  btn.textContent = "Copy";
  btn.onclick = (e) => {
    e.stopPropagation();
    copyText(code.textContent, btn, "Copy");
  };
  topbar.append(badge, btn);
  pre.prepend(topbar);
}

for (const displayMath of document.querySelectorAll(".prose .katex-display")) {
  const tex = displayMath.querySelector("annotation")?.textContent?.trim();
  if (!tex) continue;
  let host = displayMath.closest(".equation");
  if (!host) {
    host = document.createElement("div");
    host.className = "math-block-wrap";
    displayMath.before(host);
    host.append(displayMath);
  }
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "blog-tex-copy";
  btn.textContent = "TeX";
  btn.title = "点击复制该公式的 LaTeX 源码";
  btn.onclick = (e) => {
    e.stopPropagation();
    copyText(tex, btn, "TeX");
  };
  host.append(btn);
}

/* 5. Figures with Descriptive Captions & Lightbox */
const zoomDialog = el("zoom");
const zoomImg = zoomDialog?.querySelector("img");
const zoomCap = el("zoomCap");

function isDescriptiveCaption(alt) {
  return Boolean(alt && !/\.(?:png|jpe?g|gif|webp|svg|avif|excalidraw)$/i.test(alt.trim()));
}

for (const img of document.querySelectorAll(".prose img")) {
  const alt = img.getAttribute("alt") || "";
  if (isDescriptiveCaption(alt) && !img.closest("a")) {
    const fig = document.createElement("figure");
    fig.className = "blog-figure";
    const cap = document.createElement("figcaption");
    cap.className = "blog-fig-caption";
    cap.textContent = alt;
    img.before(fig);
    fig.append(img, cap);
  }
}

document.addEventListener("click", (e) => {
  if (!e.target.closest("#preferences") && !e.target.closest("#fonts")) {
    menu?.classList.remove("open");
    el("preferences")?.classList.remove("active");
  }
  if (e.target.matches(".prose img") && !e.target.closest("a") && zoomDialog && zoomImg) {
    zoomImg.src = e.target.src;
    const alt = e.target.getAttribute("alt") || "";
    if (zoomCap) zoomCap.textContent = isDescriptiveCaption(alt) ? alt : "";
    zoomDialog.showModal();
  }
});
zoomDialog?.addEventListener("click", () => zoomDialog.close());

/* 6. Mermaid Diagrams */
const diagrams = [...document.querySelectorAll('.prose pre > code[class~="language-mermaid" i]')].map(
  (code) => ({
    pre: code.parentElement,
    source: code.textContent,
    figure: document.createElement("div"),
  }),
);
let generation = 0;
async function renderDiagrams() {
  if (!diagrams.length || !window.mermaid) return;
  const run = ++generation;
  const dark = page.dataset.theme === "dark";
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: "strict",
    suppressErrorRendering: true,
    theme: dark ? "dark" : "neutral",
    fontFamily: 'system-ui, "PingFang SC", sans-serif',
    gantt: { leftPadding: 152 },
  });
  for (const [index, { pre, source, figure }] of diagrams.entries()) {
    const scratch = document.createElement("div");
    scratch.className = "diagram-measure";
    document.body.append(scratch);
    try {
      const { svg } = await mermaid.render(`blog-diagram-${run}-${index}`, source, scratch);
      if (run !== generation) return;
      figure.className = "diagram";
      figure.innerHTML = svg;
      const drawing = figure.querySelector("svg");
      const width = drawing.viewBox.baseVal.width;
      if (width) drawing.style.minWidth = `${width * 0.82}px`;
      pre.before(figure);
      pre.hidden = true;
    } catch (error) {
      if (run !== generation) return;
      figure.remove();
      pre.hidden = false;
      console.warn("Mermaid 图表渲染失败，保留源代码", error);
    } finally {
      scratch.remove();
    }
  }
  resetTracking();
}
renderDiagrams();

/* 7. Giscus Comments */
const comments = document.querySelector(".giscus");
const commentTheme = () =>
  comments?.dataset[page.dataset.theme === "dark" ? "themeDark" : "themeLight"] ||
  page.dataset.theme;

if (comments) {
  const script = document.createElement("script");
  Object.assign(script.dataset, comments.dataset, {
    theme: commentTheme(),
    loading: "lazy",
  });
  delete script.dataset.themeDark;
  delete script.dataset.themeLight;
  script.src = "https://giscus.app/client.js";
  script.crossOrigin = "anonymous";
  script.async = true;
  comments.append(script);
}

/* 8. Gwern / Distill Hover Popovers (Footnotes, Equation \ref, and Section/Block Wikilinks) */
const hoverPop = document.createElement("div");
hoverPop.className = "blog-fn-popover";
document.body.append(hoverPop);
let hideTimer = null;
const docCache = new Map([[location.pathname, document]]);

function showPopover(anchor, extraClass = "") {
  clearTimeout(hideTimer);
  hoverPop.className = "blog-fn-popover visible" + (extraClass ? " " + extraClass : "");
  const rect = anchor.getBoundingClientRect();
  const popRect = hoverPop.getBoundingClientRect();
  const left = Math.min(window.innerWidth - popRect.width - 16, Math.max(16, rect.left - 20));
  let top = rect.top - popRect.height - 10;
  if (top < 60) top = rect.bottom + 10;
  hoverPop.style.left = `${left}px`;
  hoverPop.style.top = `${top}px`;
}

function scheduleHidePopover() {
  clearTimeout(hideTimer);
  hideTimer = setTimeout(() => hoverPop.classList.remove("visible"), 140);
}
hoverPop.addEventListener("mouseenter", () => clearTimeout(hideTimer));
hoverPop.addEventListener("mouseleave", scheduleHidePopover);

function extractPreviewFragment(doc, targetId) {
  const prose = doc.querySelector(".prose");
  if (!prose) return null;
  if (targetId) {
    const target = doc.getElementById(targetId);
    if (!target) return null;
    if (/^H[1-6]$/.test(target.tagName)) {
      const level = Number(target.tagName[1]);
      const frag = document.createElement("div");
      const heading = document.createElement("div");
      heading.className = "blog-preview-title";
      heading.textContent = target.textContent;
      frag.append(heading);
      let cur = target.nextElementSibling;
      let count = 0;
      while (cur && count < 6) {
        if (/^H[1-6]$/.test(cur.tagName) && Number(cur.tagName[1]) <= level) break;
        frag.append(cur.cloneNode(true));
        cur = cur.nextElementSibling;
        count++;
      }
      return frag;
    }
    const clone = target.cloneNode(true);
    if (clone.tagName === "DETAILS") clone.open = true;
    return clone;
  }
  const frag = document.createElement("div");
  const title = doc.querySelector(".blog-article-title")?.textContent;
  const meta = doc.querySelector(".blog-article-meta")?.textContent?.replace(/\s+/g, " ").trim();
  if (meta) {
    const k = document.createElement("div");
    k.className = "blog-preview-kicker";
    k.textContent = meta;
    frag.append(k);
  }
  if (title) {
    const h = document.createElement("div");
    h.className = "blog-preview-title";
    h.textContent = title;
    frag.append(h);
  }
  let count = 0;
  for (const child of prose.children) {
    if (count >= 3) break;
    if (child.matches("p, details.callout, ul, ol, blockquote")) {
      const c = child.cloneNode(true);
      if (c.tagName === "DETAILS") c.open = true;
      frag.append(c);
      count++;
    }
  }
  return frag;
}

for (const fnLink of document.querySelectorAll('.prose sup.fn-ref a[href^="#"]')) {
  fnLink.addEventListener("mouseenter", () => {
    const id = decodeURIComponent(fnLink.getAttribute("href").slice(1));
    const item = el(id);
    if (!item) return;
    hoverPop.replaceChildren(item.querySelector(".footnote-body")?.cloneNode(true) || item.cloneNode(true));
    showPopover(fnLink);
  });
  fnLink.addEventListener("mouseleave", scheduleHidePopover);
}

for (const eqLink of document.querySelectorAll('.prose a.eq-ref[href^="#eq-"]')) {
  const id = "eq-" + decodeURIComponent(eqLink.getAttribute("href").slice(4));
  eqLink.addEventListener("mouseenter", () => {
    const eqEl = el(id);
    if (!eqEl) return;
    hoverPop.replaceChildren(eqEl.cloneNode(true));
    showPopover(eqLink, "blog-eq-popover");
  });
  eqLink.addEventListener("mouseleave", scheduleHidePopover);
  eqLink.addEventListener("click", (e) => {
    const eqEl = el(id);
    if (!eqEl) return;
    e.preventDefault();
    hoverPop.classList.remove("visible");
    openParentCallouts(eqEl);
    eqEl.scrollIntoView({ behavior: "smooth", block: "center" });
    flashTarget(eqEl);
    history.replaceState(null, "", `#${encodeURIComponent(id)}`);
  });
}

for (const link of document.querySelectorAll(".prose a[href]")) {
  if (
    link.classList.contains("eq-ref") ||
    link.classList.contains("unpublished") ||
    link.closest("sup.fn-ref")
  ) {
    continue;
  }
  const rawHref = link.getAttribute("href") || "";
  if (/^(?:https?:|mailto:)/i.test(rawHref) || rawHref.includes("index.html")) continue;

  let hoverToken = 0;
  link.addEventListener("mouseenter", async () => {
    const token = ++hoverToken;
    try {
      const resolved = new URL(rawHref, location.href);
      if (resolved.origin !== location.origin || !resolved.pathname.endsWith(".html")) return;
      let doc = docCache.get(resolved.pathname);
      if (!doc) {
        const res = await fetch(resolved.pathname);
        if (!res.ok) return;
        doc = new DOMParser().parseFromString(await res.text(), "text/html");
        docCache.set(resolved.pathname, doc);
      }
      if (token !== hoverToken) return;
      const targetId = resolved.hash ? decodeURIComponent(resolved.hash.slice(1)) : "";
      const frag = extractPreviewFragment(doc, targetId);
      if (!frag) return;
      hoverPop.replaceChildren(frag);
      showPopover(link);
    } catch {}
  });
  link.addEventListener("mouseleave", () => {
    hoverToken++;
    scheduleHidePopover();
  });
}

/* 9. Interactive Local / Global Relationship Graph */
let syncGraphColors = () => {};
(function initGraphView() {
  const container = el("graphContainer");
  const canvas = el("graphCanvas");
  const globalBtn = el("graphGlobalBtn");
  const expandBtn = el("graphExpandBtn");
  const posts = window.BLOG_POSTS_INDEX || [];
  const currentSlug = document.querySelector("main.reading")?.dataset.slug || "";
  if (!container || !canvas || !posts.length) return;

  const ctx = canvas.getContext("2d");
  const bySlug = new Map(posts.map((p) => [p.slug, p]));
  let isGlobal = false;
  let nodes = [];
  let edges = [];
  let alpha = 1;
  let rafId = 0;
  let hovered = null;
  let dragged = null;
  let panX = 0;
  let panY = 0;
  let scale = 1;
  let pointerStart = null;
  let didMove = false;
  let palette = {};

  function updatePalette() {
    const dark = page.dataset.theme === "dark";
    palette = {
      node: dark ? "#a6b1c8" : "#3b4458",
      nodeDim: dark ? "rgba(166, 177, 200, 0.22)" : "rgba(59, 68, 88, 0.2)",
      hub: dark ? "#89b4fa" : "#274690",
      edge: dark ? "rgba(138, 154, 188, 0.26)" : "rgba(125, 138, 165, 0.34)",
      edgeActive: dark ? "rgba(137, 180, 250, 0.78)" : "rgba(39, 70, 144, 0.72)",
      edgeDim: dark ? "rgba(138, 154, 188, 0.08)" : "rgba(125, 138, 165, 0.1)",
      text: dark ? "#e5eaf3" : "#1c202b",
      textMuted: dark ? "rgba(229, 234, 243, 0.68)" : "rgba(28, 32, 43, 0.72)",
    };
  }

  function buildGraph() {
    const includeSlugs = new Set();
    if (isGlobal) {
      for (const p of posts) includeSlugs.add(p.slug);
    } else {
      if (bySlug.has(currentSlug)) includeSlugs.add(currentSlug);
      for (const p of posts) {
        const out = p.links || [];
        if (p.slug === currentSlug) out.forEach((s) => bySlug.has(s) && includeSlugs.add(s));
        else if (out.includes(currentSlug)) includeSlugs.add(p.slug);
      }
    }

    const edgeSet = new Set();
    edges = [];
    const degree = new Map([...includeSlugs].map((s) => [s, 0]));
    for (const slug of includeSlugs) {
      const p = bySlug.get(slug);
      for (const target of p?.links || []) {
        if (!includeSlugs.has(target) || target === slug) continue;
        const key = slug < target ? `${slug}|${target}` : `${target}|${slug}`;
        if (edgeSet.has(key)) continue;
        edgeSet.add(key);
        edges.push({ a: slug, b: target });
        degree.set(slug, (degree.get(slug) || 0) + 1);
        degree.set(target, (degree.get(target) || 0) + 1);
      }
    }

    const list = [...includeSlugs];
    const spread = isGlobal ? 120 : 54;
    const nodeMap = new Map();
    nodes = list.map((slug, idx) => {
      const post = bySlug.get(slug);
      const isCurrent = slug === currentSlug;
      const deg = degree.get(slug) || 0;
      const angle = (idx / Math.max(1, list.length)) * Math.PI * 2;
      const r = isCurrent ? 0 : spread * (0.55 + 0.45 * ((idx % 5) / 4));
      const n = {
        slug,
        title: post.title,
        url: `${slug}.html`,
        isCurrent,
        radius: isCurrent ? 6.4 : Math.min(7.4, 3.8 + Math.sqrt(deg) * 0.9),
        x: Math.cos(angle) * r,
        y: Math.sin(angle) * r,
        vx: 0,
        vy: 0,
        neighbors: new Set(),
      };
      nodeMap.set(slug, n);
      return n;
    });

    edges = edges.map((e) => {
      const na = nodeMap.get(e.a);
      const nb = nodeMap.get(e.b);
      na.neighbors.add(nb);
      nb.neighbors.add(na);
      return { source: na, target: nb };
    });

    panX = 0;
    panY = 0;
    scale = isGlobal ? (container.classList.contains("expanded") ? 0.95 : 0.62) : 1;
    wake(1);
  }

  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  function stepPhysics() {
    const n = nodes.length;
    const repulsion = isGlobal ? 340 : 460;
    const targetLen = isGlobal ? 42 : 58;
    for (let i = 0; i < n; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < n; j++) {
        const b = nodes[j];
        let dx = b.x - a.x || 0.01;
        let dy = b.y - a.y || 0.01;
        const d2 = Math.max(36, dx * dx + dy * dy);
        const f = (repulsion * alpha) / d2;
        const dist = Math.sqrt(d2);
        const fx = (dx / dist) * f;
        const fy = (dy / dist) * f;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }
    for (const { source: a, target: b } of edges) {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.max(1, Math.hypot(dx, dy));
      const f = (dist - targetLen) * 0.045 * alpha;
      const fx = (dx / dist) * f;
      const fy = (dy / dist) * f;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }
    for (const node of nodes) {
      if (node === dragged) {
        node.vx = 0;
        node.vy = 0;
        continue;
      }
      const gravity = node.isCurrent && !isGlobal ? 0.08 : 0.018;
      node.vx = (node.vx - node.x * gravity * alpha) * 0.78;
      node.vy = (node.vy - node.y * gravity * alpha) * 0.78;
      node.x += node.vx;
      node.y += node.vy;
    }
  }

  function toScreen(node, cx, cy) {
    return [cx + panX + node.x * scale, cy + panY + node.y * scale];
  }

  function toWorld(sx, sy, cx, cy) {
    return [(sx - cx - panX) / scale, (sy - cy - panY) / scale];
  }

  function draw() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const cx = w / 2;
    const cy = h / 2;
    ctx.clearRect(0, 0, w, h);

    for (const { source: a, target: b } of edges) {
      const [ax, ay] = toScreen(a, cx, cy);
      const [bx, by] = toScreen(b, cx, cy);
      const active = hovered && (a === hovered || b === hovered);
      ctx.strokeStyle = hovered ? (active ? palette.edgeActive : palette.edgeDim) : palette.edge;
      ctx.lineWidth = active ? 1.35 : 0.9;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }

    const showAllLabels = !isGlobal || container.classList.contains("expanded") || scale > 1.05;
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";

    for (const node of nodes) {
      const [nx, ny] = toScreen(node, cx, cy);
      const related = !hovered || node === hovered || hovered.neighbors.has(node);
      const r = node.radius * (node === hovered ? 1.22 : 1);

      if (node.isCurrent || node === hovered) {
        ctx.fillStyle = node.isCurrent ? "rgba(39, 70, 144, 0.16)" : "rgba(137, 180, 250, 0.16)";
        ctx.beginPath();
        ctx.arc(nx, ny, r + 4, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = node.isCurrent
        ? palette.hub
        : related
          ? palette.node
          : palette.nodeDim;
      ctx.beginPath();
      ctx.arc(nx, ny, r, 0, Math.PI * 2);
      ctx.fill();

      if (node === hovered || node.isCurrent || (showAllLabels && related && nodes.length <= 24) || (container.classList.contains("expanded") && related)) {
        ctx.fillStyle = node === hovered || node.isCurrent ? palette.text : palette.textMuted;
        const label = node.title.length > 14 && node !== hovered ? node.title.slice(0, 13) + "…" : node.title;
        ctx.fillText(label, nx, ny + r + 4);
      }
    }
  }

  function tick() {
    rafId = 0;
    stepPhysics();
    draw();
    alpha *= 0.94;
    if (alpha > 0.015 || dragged) rafId = requestAnimationFrame(tick);
  }

  function wake(nextAlpha = 0.6) {
    alpha = Math.max(alpha, nextAlpha);
    if (!rafId) rafId = requestAnimationFrame(tick);
  }

  function hitNode(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    for (let i = nodes.length - 1; i >= 0; i--) {
      const [nx, ny] = toScreen(nodes[i], cx, cy);
      if (Math.hypot(sx - nx, sy - ny) <= nodes[i].radius + 5) return nodes[i];
    }
    return null;
  }

  canvas.addEventListener("pointerdown", (e) => {
    const hit = hitNode(e.clientX, e.clientY);
    pointerStart = { x: e.clientX, y: e.clientY, panX, panY };
    didMove = false;
    dragged = hit;
    canvas.setPointerCapture(e.pointerId);
    if (dragged) wake(0.45);
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!pointerStart) {
      const hit = hitNode(e.clientX, e.clientY);
      if (hit !== hovered) {
        hovered = hit;
        canvas.style.cursor = hit ? "pointer" : "grab";
        draw();
      }
      return;
    }
    const dx = e.clientX - pointerStart.x;
    const dy = e.clientY - pointerStart.y;
    if (Math.hypot(dx, dy) > 3) didMove = true;
    if (dragged) {
      const rect = canvas.getBoundingClientRect();
      const [wx, wy] = toWorld(e.clientX - rect.left, e.clientY - rect.top, rect.width / 2, rect.height / 2);
      dragged.x = wx;
      dragged.y = wy;
      wake(0.35);
    } else {
      panX = pointerStart.panX + dx;
      panY = pointerStart.panY + dy;
      draw();
    }
  });

  canvas.addEventListener("pointerup", (e) => {
    const clicked = !didMove && dragged;
    dragged = null;
    pointerStart = null;
    if (clicked && !clicked.isCurrent) {
      location.assign(clicked.url);
    }
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      scale = Math.min(2.6, Math.max(0.35, scale * factor));
      draw();
    },
    { passive: false },
  );

  globalBtn?.addEventListener("click", () => {
    isGlobal = !isGlobal;
    globalBtn.classList.toggle("active", isGlobal);
    buildGraph();
  });

  function toggleExpand(force) {
    const next = typeof force === "boolean" ? force : !container.classList.contains("expanded");
    container.classList.toggle("expanded", next);
    expandBtn?.classList.toggle("active", next);
    scale = isGlobal ? (next ? 0.95 : 0.62) : (next ? 1.25 : 1);
    resizeCanvas();
    wake(0.3);
  }
  expandBtn?.addEventListener("click", () => toggleExpand());

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && container.classList.contains("expanded")) {
      toggleExpand(false);
    }
  });

  syncGraphColors = () => {
    updatePalette();
    draw();
  };

  updatePalette();
  resizeCanvas();
  buildGraph();
  new ResizeObserver(resizeCanvas).observe(container);
})();

/* 10. Theme Toggle & Global Reader Keyboard Shortcuts */
el("theme")?.addEventListener("click", () => {
  page.dataset.theme = page.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", page.dataset.theme);
  syncThemeIcons();
  syncGraphColors();
  renderDiagrams();
  document
    .querySelector(".giscus-frame")
    ?.contentWindow.postMessage(
      { giscus: { setConfig: { theme: commentTheme() } } },
      "https://giscus.app",
    );
});

document.addEventListener("keydown", (e) => {
  if (e.isComposing || e.keyCode === 229) return;
  if (e.key === "Escape") {
    menu?.classList.remove("open");
    el("preferences")?.classList.remove("active");
    hoverPop.classList.remove("visible");
  }
  if (
    e.key.toLowerCase() === "z" &&
    !e.metaKey &&
    !e.ctrlKey &&
    !e.altKey &&
    !document.querySelector("dialog[open]") &&
    !e.target.closest("input, textarea, [contenteditable]")
  ) {
    toggleFocusMode();
  }
});
