const el = (id) => document.getElementById(id);
const page = document.documentElement;
const menu = el("fonts");
const sidebar = document.querySelector(".reader-toc");
const toc = sidebar.querySelector("details");
const links = [...toc.querySelectorAll("a")];
if (!links.length) sidebar.hidden = true;
if (innerWidth <= 900) toc.open = false;
const headings = links.map((l) => el(decodeURIComponent(l.hash.slice(1))));
const bar = document.querySelector("progress");
let activeIndex = -1;
function track() {
  bar.value = scrollY / Math.max(1, page.scrollHeight - innerHeight);
  const current = headings.findLastIndex((h) => h?.getClientRects().length && h.getBoundingClientRect().top <= 120);
  if (current === activeIndex) return;
  links[activeIndex]?.classList.remove("active");
  activeIndex = current;
  const link = links[current];
  if (!link) return;
  link.classList.add("active");
  if (!toc.open || innerWidth <= 900 || !sidebar.offsetHeight) return;
  const item = link.getBoundingClientRect();
  const box = sidebar.getBoundingClientRect();
  if (item.top < box.top || item.bottom > box.bottom) {
    sidebar.scrollTop += item.top - box.top - (box.height - item.height) / 2;
  }
}
function reveal() {
  if (!location.hash) return;
  let target;
  try { target = el(decodeURIComponent(location.hash.slice(1))); } catch { return; }
  if (!target) return;
  for (let p = target; p; p = p.parentElement) {
    if (p.tagName === "DETAILS") p.open = true;
  }
  target.scrollIntoView();
}
window.addEventListener("hashchange", reveal);
window.addEventListener("scroll", track, { passive: true });
function resetTracking() {
  links[activeIndex]?.classList.remove("active");
  activeIndex = -1;
  track();
}
window.addEventListener("resize", resetTracking);
document.addEventListener("toggle", resetTracking, true);
document.fonts.ready.then(resetTracking);
function prefs() {
  page.dataset.size = localStorage.getItem("reader_size") || "md";
  page.classList.toggle("focus", localStorage.getItem("reader_zen") === "1");
  resetTracking();
}
function focusMode() {
  localStorage.setItem("reader_zen", page.classList.contains("focus") ? "0" : "1");
  prefs();
}
prefs();
reveal();
const comments = document.querySelector(".giscus");
const commentTheme = () => comments?.dataset[page.dataset.theme === "dark" ? "themeDark" : "themeLight"] || page.dataset.theme;
el("theme").onclick = () => {
  page.dataset.theme = page.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", page.dataset.theme);
  renderDiagrams();
  document
    .querySelector(".giscus-frame")
    ?.contentWindow.postMessage(
      { giscus: { setConfig: { theme: commentTheme() } } },
      "https://giscus.app",
    );
};
el("preferences").onclick = () => menu.classList.toggle("open");
el("size").onclick = () => {
  localStorage.setItem("reader_size", { md: "lg", lg: "sm", sm: "md" }[page.dataset.size] || "md");
  prefs();
};
el("zen").onclick = focusMode;
document.addEventListener("click", (e) => {
  const font = e.target.dataset.font;
  if (font && menu.contains(e.target)) {
    page.dataset.font = font;
    localStorage.setItem("blog_font_preset", font);
  }
  if (!e.target.closest("#preferences")) menu.classList.remove("open");
  if (e.target.matches(".prose img") && !e.target.closest("a")) {
    el("zoom").querySelector("img").src = e.target.src;
    el("zoom").showModal();
  }
});
el("zoom").onclick = () => el("zoom").close();
document.addEventListener("keydown", (e) => {
  if (e.isComposing || e.keyCode === 229) return;
  if (e.key === "Escape") menu.classList.remove("open");
  if (
    e.key.toLowerCase() === "z" &&
    !e.metaKey &&
    !e.ctrlKey &&
    !e.altKey &&
    !document.querySelector("dialog[open]")
  ) {
    focusMode();
  }
});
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
async function copy(value, node) {
  try {
    await navigator.clipboard.writeText(value);
    node.title = "已复制";
    if (node.classList.contains("copy")) node.textContent = "已复制";
    setTimeout(() => {
      node.title = "点击复制";
      if (node.classList.contains("copy")) node.textContent = "复制";
    }, 1300);
  } catch {
    node.title = "请手动选择并复制";
  }
}
for (const code of document.querySelectorAll(".prose pre code")) {
  const button = document.createElement("button");
  button.className = "copy";
  button.textContent = "复制";
  button.onclick = () => copy(code.textContent, button);
  code.before(button);
}
// Keep the original code (and its copy button) available if a diagram fails.
const diagrams = [...document.querySelectorAll('.prose pre > code[class~="language-mermaid" i]')]
  .map(code => ({
    pre: code.parentElement,
    source: code.textContent,
    figure: document.createElement("div"),
  }));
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
    // Measure outside the article so closed callouts cannot collapse the SVG.
    const scratch = document.createElement("div");
    scratch.className = "diagram-measure";
    document.body.append(scratch);
    try {
      const { svg } = await mermaid.render(`blog-diagram-${run}-${index}`, source, scratch);
      if (run !== generation) return;
      figure.className = "diagram";
      figure.innerHTML = svg;
      // Keep labels readable on narrow screens and scroll only the diagram.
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

for (const math of document.querySelectorAll(".katex-display")) {
  math.title = "点击复制 LaTeX";
  math.onclick = () => {
    const tex = math.querySelector("annotation");
    if (tex) copy(tex.textContent, math);
  };
}
