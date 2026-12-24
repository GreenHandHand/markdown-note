const el = (id) => document.getElementById(id);
const page = document.documentElement;
const menu = el("fonts");
const toc = document.querySelector("aside details");
const links = [...toc.querySelectorAll("a")];
if (!links.length) toc.hidden = true;
if (innerWidth <= 900) toc.open = false;
const headings = links.map((l) => el(decodeURIComponent(l.hash.slice(1))));
const bar = document.querySelector("progress");
function track() {
  bar.value = scrollY / Math.max(1, page.scrollHeight - innerHeight);
  const current = headings.findLastIndex((h) => h?.getBoundingClientRect().top <= 120);
  links.forEach((a, i) => a.classList.toggle("active", i === current));
}
function reveal() {
  if (!location.hash) return;
  const target = el(decodeURIComponent(location.hash.slice(1)));
  if (!target) return;
  for (let p = target; p; p = p.parentElement) {
    if (p.tagName === "DETAILS") p.open = true;
  }
  target.scrollIntoView();
}
window.addEventListener("hashchange", reveal);
window.addEventListener("scroll", track, { passive: true });
track();
reveal();
function prefs() {
  page.dataset.size = localStorage.getItem("reader_size") || "md";
  page.classList.toggle("focus", localStorage.getItem("reader_zen") === "1");
}
function focusMode() {
  localStorage.setItem("reader_zen", page.classList.contains("focus") ? "0" : "1");
  prefs();
}
prefs();
el("theme").onclick = () => {
  page.dataset.theme = page.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", page.dataset.theme);
  document
    .querySelector(".giscus-frame")
    ?.contentWindow.postMessage(
      { giscus: { setConfig: { theme: page.dataset.theme } } },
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
const comments = document.querySelector(".giscus");
if (comments) {
  const script = document.createElement("script");
  Object.assign(script.dataset, comments.dataset, {
    mapping: "specific",
    theme: page.dataset.theme,
    lang: "zh-CN",
    loading: "lazy",
  });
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
for (const math of document.querySelectorAll(".katex-display")) {
  math.title = "点击复制 LaTeX";
  math.onclick = () => {
    const tex = math.querySelector("annotation");
    if (tex) copy(tex.textContent, math);
  };
}
