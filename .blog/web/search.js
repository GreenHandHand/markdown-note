import { results } from "./matching.js";

const root = new URL("../", import.meta.url);
const dialog = document.createElement("dialog");
dialog.setAttribute("aria-label", "搜索全部文章");
dialog.className = "site-search";
dialog.innerHTML =
  '<form method="dialog">' +
  '<svg class="cmd-search-icon" width="15.5" height="15.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>' +
  '<input type="search" aria-label="搜索文章" placeholder="搜索文章标题、专题、标签或内容摘要…" autocomplete="off">' +
  '<button type="submit" class="cmd-kbd" aria-label="关闭搜索">ESC</button>' +
  "</form>" +
  '<section role="listbox" aria-label="结果"></section>';
document.body.append(dialog);

const input = dialog.querySelector("input");
const list = dialog.querySelector("section");
let selected = 0;

function select(i) {
  const rows = list.querySelectorAll("a");
  const n = rows.length;
  if (!n) return;
  rows[selected]?.setAttribute("aria-selected", "false");
  selected = (i + n) % n;
  const item = rows[selected];
  item.setAttribute("aria-selected", "true");
  input.setAttribute("aria-activedescendant", item.id);
  item.scrollIntoView({ block: "nearest", behavior: "instant" });
}

function refresh() {
  const matches = results(window.BLOG_POSTS_INDEX, input.value).slice(0, 30);
  input.removeAttribute("aria-activedescendant");
  list.replaceChildren();
  for (const [i, post] of matches.entries()) {
    const row = document.createElement("a");
    row.href = new URL(post.url, root);
    row.id = "match-" + i;
    row.role = "option";
    row.tabIndex = -1;

    const main = document.createElement("div");
    main.className = "cmd-item-main";
    const title = document.createElement("div");
    title.className = "cmd-item-title";
    title.textContent = post.title;
    main.append(title);
    if (post.summary) {
      const sub = document.createElement("div");
      sub.className = "cmd-item-sub";
      sub.textContent = post.summary;
      main.append(sub);
    }

    const category = document.createElement("small");
    category.textContent = post.category;
    row.append(main, category);
    list.append(row);
  }
  if (!matches.length) {
    const empty = document.createElement("div");
    empty.className = "cmd-empty";
    empty.textContent = "未找到匹配文章";
    list.append(empty);
    return;
  }
  select(0);
}

function toggle() {
  if (dialog.open) return dialog.close();
  dialog.showModal();
  input.value = "";
  input.focus();
  refresh();
}

document.addEventListener("click", (e) => {
  if (e.target.closest("#openSearchBtn, #blogNoteSearchBtn")) toggle();
});
input.addEventListener("input", refresh);
dialog.addEventListener("click", (e) => {
  if (e.target === dialog) dialog.close();
});

document.addEventListener("keydown", (e) => {
  if (e.isComposing || e.keyCode === 229) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    toggle();
    return;
  }
  if (!dialog.open) return;
  if (e.key === "Escape") {
    e.preventDefault();
    dialog.close();
    return;
  }
  if (e.target !== input) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    select(selected + (e.key === "ArrowDown" ? 1 : -1));
  } else if (e.key === "Enter") {
    e.preventDefault();
    const link = list.querySelectorAll("a")[selected];
    if (link) {
      dialog.close();
      location.assign(link.href);
    }
  }
});
