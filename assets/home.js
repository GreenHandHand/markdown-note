import { rank, esc, compareTopicPosts } from "./matching.js";
const POSTS = window.BLOG_POSTS_INDEX || [];
const byId = (id) => document.getElementById(id);
const query = byId("inlineFilterInput");
let state = {};
let sortMode = localStorage.getItem("blog_sort_mode") || "newest";
let compact = localStorage.getItem("blog_compact_mode") === "1";

/* Subtle Catppuccin Multi-Hue Mapping per Topic */
const TOPIC_HUE_PRESETS = {
  ALL: "var(--ctp-blue)",
  强化学习: "var(--ctp-blue)",
  深度学习: "var(--ctp-mauve)",
  Agent: "var(--ctp-pink)",
  线性代数: "var(--ctp-sapphire)",
  矩阵分析: "var(--ctp-teal)",
  概率论与数理统计: "var(--ctp-green)",
  机器学习: "var(--ctp-mauve)",
  Rust: "var(--ctp-peach)",
  并行编程原理: "var(--ctp-yellow)",
  数据结构与算法: "var(--ctp-green)",
  操作系统: "var(--ctp-lavender)",
  计算机组成原理: "var(--ctp-maroon)",
  计算机网络: "var(--ctp-sapphire)",
  计算机图形学: "var(--ctp-pink)",
};
const FALLBACK_HUES = [
  "var(--ctp-blue)",
  "var(--ctp-mauve)",
  "var(--ctp-sapphire)",
  "var(--ctp-teal)",
  "var(--ctp-peach)",
  "var(--ctp-green)",
  "var(--ctp-lavender)",
  "var(--ctp-pink)",
];
function topicHue(cat) {
  if (!cat || Object.hasOwn(TOPIC_HUE_PRESETS, cat)) return TOPIC_HUE_PRESETS[cat || "ALL"];
  let h = 0;
  for (const ch of String(cat)) h = (h * 31 + ch.codePointAt(0)) >>> 0;
  return FALLBACK_HUES[h % FALLBACK_HUES.length];
}

/* 1. Theme & Font Sync */
function syncThemeIcons() {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  byId("iconSun").style.display = isDark ? "block" : "none";
  byId("iconMoon").style.display = isDark ? "none" : "block";
}
byId("themeToggleBtn").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("theme", next);
  syncThemeIcons();
});
syncThemeIcons();
const fontBtn = byId("fontPresetBtn");
const fontPop = byId("fontPopover");
function syncFontUI() {
  const cur = document.documentElement.getAttribute("data-font") || "songti-georgia";
  fontPop.querySelectorAll("[data-font]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.font === cur);
  });
  fontBtn.classList.toggle("active", fontPop.classList.contains("open"));
}
fontBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fontPop.classList.toggle("open");
  syncFontUI();
});
fontPop.addEventListener("click", (e) => {
  e.stopPropagation();
  const opt = e.target.closest("[data-font]");
  if (!opt) return;
  const preset = opt.dataset.font;
  document.documentElement.setAttribute("data-font", preset);
  localStorage.setItem("blog_font_preset", preset);
  fontPop.classList.remove("open");
  syncFontUI();
  requestAnimationFrame(() => {
    syncNavUnderline();
    syncRailDot();
  });
});
document.addEventListener("click", () => {
  if (fontPop.classList.contains("open")) {
    fontPop.classList.remove("open");
    syncFontUI();
  }
});
syncFontUI();
/* 2. Centered Top Nav Sliding Underline */
const navLinksEl = byId("navLinks");
const navUnderlineEl = byId("navUnderline");
function syncNavUnderline() {
  const activeBtn = navLinksEl.querySelector(".nav-link.active");
  if (!activeBtn) return;
  navUnderlineEl.style.width = `${activeBtn.offsetWidth}px`;
  navUnderlineEl.style.transform = `translateX(${activeBtn.offsetLeft}px)`;
}
function switchView(view) {
  document.querySelectorAll(".nav-link").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.dataset.view === view));
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  document.querySelectorAll(".view-panel").forEach((p) => {
    p.classList.toggle("active", p.id === "view-" + view);
  });
  syncNavUnderline();
  if (view === "writing") requestAnimationFrame(syncRailDot);
}
/* 3. Cardless 3-Column Random Notes Showcase */
const RANDOM_SESSION_KEY = "blog_random_picks";
let currentRandomSlugs = [];
function pickRandomPosts(count = 3, excludeSlugs = []) {
  if (POSTS.length <= count) return [...POSTS];
  const excluded = new Set(excludeSlugs);
  let pool = POSTS.filter((p) => !excluded.has(p.slug));
  if (pool.length < count) pool = [...POSTS];
  const shuffled = [...pool];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  const picked = [];
  const usedCats = new Set();
  for (const p of shuffled) {
    if (picked.length >= count) break;
    if (!usedCats.has(p.category)) {
      picked.push(p);
      usedCats.add(p.category);
    }
  }
  for (const p of shuffled) {
    if (picked.length >= count) break;
    if (!picked.includes(p)) picked.push(p);
  }
  return picked;
}
function loadInitialRandomPosts() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(RANDOM_SESSION_KEY) || "null");
    if (Array.isArray(saved) && saved.length) {
      const bySlug = new Map(POSTS.map((p) => [p.slug, p]));
      const restored = saved.map((s) => bySlug.get(s)).filter(Boolean);
      if (restored.length === Math.min(3, POSTS.length)) return restored;
    }
  } catch {}
  return pickRandomPosts(3);
}
function renderRandomNotes(chosen = loadInitialRandomPosts()) {
  const sec = byId("featuredSection");
  const wrap = byId("featuredColumns");
  const shuffleBtn = byId("shuffleFeaturedBtn");
  if (!chosen.length) {
    sec.style.display = "none";
    return;
  }
  currentRandomSlugs = chosen.map((p) => p.slug);
  try {
    sessionStorage.setItem(RANDOM_SESSION_KEY, JSON.stringify(currentRandomSlugs));
  } catch {}
  if (shuffleBtn) shuffleBtn.hidden = POSTS.length <= 3;
  wrap.style.setProperty("--features", chosen.length);
  wrap.innerHTML = chosen
    .map((p, idx) => {
      const num = String(idx + 1).padStart(2, "0");
      const hue = topicHue(p.category);
      return `
      <a class="feat-col" href="${esc(p.url)}" style="--topic-hue:${hue}">
        <div class="feat-kicker">
          <span class="feat-num tabular">${num}</span>
          <span class="feat-cat">${esc(p.category)}</span>
        </div>
        <h3 class="feat-title">${esc(p.title)}</h3>
        <p class="feat-summary">${esc(p.summary)}</p>
      </a>
    `;
    })
    .join("");
}
byId("shuffleFeaturedBtn")?.addEventListener("click", (e) => {
  const btn = e.currentTarget;
  btn.classList.remove("spinning");
  void btn.offsetWidth;
  btn.classList.add("spinning");
  renderRandomNotes(pickRandomPosts(3, currentRandomSlugs));
});
/* 4. Topic Sidebar Rail with Multi-Hue Sliding Active Dot */
function getCategoryCounts() {
  const map = new Map();
  POSTS.forEach((p) => map.set(p.category, (map.get(p.category) || 0) + 1));
  return Array.from(map.entries()).sort((a, b) => b[1] - a[1]);
}
function syncRailDot() {
  const rail = byId("categoryRail");
  const dot = byId("railDot");
  const activeBtn = rail.querySelector(".rail-item.active");
  if (!activeBtn || !dot) return;
  const centerOffset = activeBtn.offsetTop + activeBtn.offsetHeight / 2 - 2.75;
  const hue = topicHue(activeBtn.dataset.cat);
  dot.style.transform = `translateY(${centerOffset}px)`;
  dot.style.background = hue;
  dot.style.setProperty("--rail-hue", hue);
}
function renderRail() {
  const rail = byId("categoryRail");
  const cats = getCategoryCounts();
  const itemsHtml = [
    `<button class="rail-item ${state.category === "ALL" ? "active" : ""}" data-cat="ALL" style="--topic-hue:${topicHue("ALL")}"><span>全部</span><span class="rail-cnt tabular">${POSTS.length}</span></button>`,
  ]
    .concat(
      cats.map(
        ([cat, cnt]) =>
          `<button class="rail-item ${state.category === cat ? "active" : ""}" data-cat="${esc(cat)}" style="--topic-hue:${topicHue(cat)}"><span>${esc(cat)}</span><span class="rail-cnt tabular">${cnt}</span></button>`,
      ),
    )
    .join("");
  rail.innerHTML = `<span class="rail-dot" id="railDot"></span>` + itemsHtml;
  requestAnimationFrame(syncRailDot);
}
const SORT_LABELS = { newest: "最新排序", oldest: "最早排序", words: "长文优先" };
if (!Object.hasOwn(SORT_LABELS, sortMode)) sortMode = "newest";
const yearDdBtn = byId("yearDdBtn");
const yearDdMenu = byId("yearDdMenu");
const sortDdBtn = byId("sortDdBtn");
const sortDdMenu = byId("sortDdMenu");
function closeInlineDropdowns() {
  yearDdMenu.classList.remove("open");
  yearDdBtn.classList.remove("open");
  sortDdMenu.classList.remove("open");
  sortDdBtn.classList.remove("open");
}
function syncDropdownLabels() {
  byId("yearDdLabel").textContent = state.year === "ALL" ? "全部年份" : state.year;
  yearDdMenu
    .querySelectorAll(".bare-dd-opt")
    .forEach((b) => b.classList.toggle("active", b.dataset.val === state.year));
  byId("sortDdLabel").textContent = SORT_LABELS[sortMode];
  sortDdMenu
    .querySelectorAll(".bare-dd-opt")
    .forEach((b) => b.classList.toggle("active", b.dataset.val === sortMode));
}
function renderStream() {
  const { category, year, query: kw } = state;
  byId("streamTitle").textContent = category === "ALL" ? "全部文章" : category;
  const list = POSTS.filter((p) => {
    if (category !== "ALL" && p.category !== category) return false;
    if (year !== "ALL" && !p.date.startsWith(year)) return false;
    return !kw || rank(p, kw) >= 0;
  });
  list.sort((a, b) => {
    if (sortMode === "oldest")
      return a.date.localeCompare(b.date) || a.title.localeCompare(b.title, "zh-CN");
    if (sortMode === "words") return b.word_count - a.word_count || b.date.localeCompare(a.date);
    return b.date.localeCompare(a.date) || a.title.localeCompare(b.title, "zh-CN");
  });
  const container = byId("entriesContainer");
  const followerEl = byId("rowFollower");
  if (followerEl) followerEl.style.opacity = "0";
  if (!list.length) {
    container.innerHTML = `<div class="empty-hint">暂无匹配文章</div>`;
    return;
  }
  const multiYears = state.year === "ALL" && new Set(list.map((p) => p.date.slice(0, 4))).size > 1;
  container.innerHTML = list
    .map((p) => {
      const dateLabel = multiYears ? p.date.slice(2) : p.date.slice(5);
      const hue = topicHue(p.category);
      return `
      <a class="entry-row" href="${esc(p.url)}" data-hue="${hue}" style="--topic-hue:${hue}">
        <span class="entry-date tabular">${esc(dateLabel)}</span>
        <div class="entry-main">
          <h3 class="entry-title">${esc(p.title)}</h3>
          <p class="entry-summary">${esc(p.summary)}</p>
        </div>
        <span class="entry-cat">${esc(p.category)}</span>
        <span class="entry-time tabular">${p.read_min} min</span>
      </a>
    `;
    })
    .join("");
  if (followerEl) {
    const stage = byId("entriesStage");
    stage.querySelectorAll(".entry-row").forEach((row) => {
      row.addEventListener("mouseenter", () => {
        followerEl.style.setProperty("--follower-hue", row.dataset.hue || "var(--ctp-lavender)");
        followerEl.style.height = `${row.offsetHeight}px`;
        followerEl.style.transform = `translateY(${row.offsetTop}px)`;
        followerEl.style.opacity = "1";
      });
    });
    stage.onmouseleave = () => {
      followerEl.style.opacity = "0";
    };
  }
}
/* Topics index */
function renderTopics() {
  const cats = getCategoryCounts();
  byId("topicsGrid").innerHTML = cats
    .map(([cat, cnt]) => {
      const items = POSTS.filter((p) => p.category === cat).sort(compareTopicPosts);
      const hue = topicHue(cat);
      return `
      <div class="topic-sec" style="--topic-hue:${hue}">
        <div class="topic-sec-head">
          <a class="topic-sec-name" href="?cat=${encodeURIComponent(cat)}#archive">${esc(cat)}</a>
          <span class="topic-sec-cnt tabular">${cnt} 篇</span>
        </div>
        <ul class="topic-sec-list">
          ${items
            .map(
              (p) => `
            <li>
              <a href="${esc(p.url)}">
                <span>${esc(p.title)}</span>
                <span class="tl-time tabular">${p.read_min} min</span>
              </a>
            </li>
          `,
            )
            .join("")}
        </ul>
      </div>
    `;
    })
    .join("");
}
const years = [...new Set(POSTS.map((p) => p.date.slice(0, 4)))].sort().reverse();
yearDdMenu.innerHTML = ["ALL", ...years]
  .map(
    (year) =>
      `<button class="bare-dd-opt" data-val="${esc(year)}">${year === "ALL" ? "全部年份" : esc(year)}</button>`,
  )
  .join("");
function restore() {
  const params = new URLSearchParams(location.search);
  state = {
    view: ["topics", "about"].includes(params.get("view")) ? params.get("view") : "writing",
    category: POSTS.some((p) => p.category === params.get("cat")) ? params.get("cat") : "ALL",
    year: years.includes(params.get("year")) ? params.get("year") : "ALL",
    query: params.get("q") || "",
  };
  query.value = state.query;
  switchView(state.view);
  renderRail();
  syncDropdownLabels();
  renderStream();
}
function navigate(changes, replace = false) {
  const next = { ...state, ...changes };
  const url = new URL(location.href);
  url.search = "";
  url.hash = "";
  if (next.view !== "writing") url.searchParams.set("view", next.view);
  if (next.category !== "ALL") url.searchParams.set("cat", next.category);
  if (next.year !== "ALL") url.searchParams.set("year", next.year);
  if (next.query) url.searchParams.set("q", next.query);
  if (url.href !== location.href) history[replace ? "replaceState" : "pushState"](null, "", url);
  if (replace) {
    state = next;
    renderStream();
  } else {
    restore();
  }
}
document.querySelectorAll(".nav-link").forEach((button) => {
  button.onclick = () => {
    navigate({ view: button.dataset.view, category: "ALL", year: "ALL", query: "" });
    window.scrollTo(0, 0);
  };
});
byId("brandHomeLink").onclick = (e) => {
  if (e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  navigate({ view: "writing", category: "ALL", query: "", year: "ALL" });
  window.scrollTo(0, 0);
};
byId("categoryRail").onclick = (e) => {
  const button = e.target.closest("[data-cat]");
  if (!button) return;
  navigate({ category: button.dataset.cat });
  if (byId("archive").getBoundingClientRect().top < 50) byId("archive").scrollIntoView();
};
query.oninput = () => navigate({ query: query.value }, true);
query.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !e.isComposing) {
    query.value = "";
    navigate({ query: "" }, true);
  }
});
function dropdown(button, menu, choose) {
  button.setAttribute("aria-haspopup", "true");
  button.onclick = () => {
    const open = menu.classList.contains("open");
    closeInlineDropdowns();
    if (!open) {
      button.classList.add("open");
      menu.classList.add("open");
    }
  };
  menu.onclick = (e) => {
    const option = e.target.closest("[data-val]");
    if (option) choose(option.dataset.val);
    closeInlineDropdowns();
    button.focus();
  };
}
dropdown(yearDdBtn, yearDdMenu, (year) => navigate({ year }));
dropdown(sortDdBtn, sortDdMenu, (mode) => {
  sortMode = mode;
  localStorage.setItem("blog_sort_mode", mode);
  syncDropdownLabels();
  renderStream();
});
document.addEventListener("click", (e) => {
  if (!e.target.closest(".inline-dd")) closeInlineDropdowns();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeInlineDropdowns();
    fontPop.classList.remove("open");
    syncFontUI();
  }
});
function setDensity(value) {
  compact = value;
  const followerEl = byId("rowFollower");
  if (followerEl) followerEl.style.opacity = "0";
  byId("entriesStage").classList.toggle("compact", compact);
  for (const [id, active] of [
    ["btnCompactView", compact],
    ["btnDetailedView", !compact],
  ]) {
    byId(id).classList.toggle("active", active);
    byId(id).setAttribute("aria-pressed", String(active));
  }
}
for (const id of ["btnCompactView", "btnDetailedView"]) {
  byId(id).onclick = () => {
    setDensity(id === "btnCompactView");
    localStorage.setItem("blog_compact_mode", compact ? "1" : "0");
  };
}
renderRandomNotes();
renderTopics();
setDensity(compact);
restore();
if (location.hash === "#archive" || state.category !== "ALL") {
  byId("archive").scrollIntoView({ behavior: "instant" });
}
window.addEventListener("popstate", restore);
function relayout() {
  syncNavUnderline();
  syncRailDot();
}
window.addEventListener("resize", relayout);
document.fonts.ready.then(relayout);
