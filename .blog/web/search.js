import { results } from "./matching.js";
const root = new URL("../", import.meta.url);
const button = document.querySelector("#openSearchBtn");
const dialog = document.createElement("dialog");
dialog.setAttribute("aria-label", "搜索全部文章");
dialog.className = "site-search";
dialog.innerHTML =
  '<form method="dialog"><input type="search" aria-label="搜索文章" placeholder="搜索文章、专题、标签或章节…" autocomplete="off"><button type="submit" aria-label="关闭搜索">关闭</button></form><section role="listbox" aria-label="结果"></section>';
document.body.append(dialog);
const input = dialog.querySelector("input");
const list = dialog.querySelector("section");
let selected = 0;
function select(i) {
  const n = list.childElementCount;
  if (!n) return;
  list.children[selected]?.setAttribute("aria-selected", "false");
  selected = (i + n) % n;
  const item = list.children[selected];
  item.setAttribute("aria-selected", "true");
  input.setAttribute("aria-activedescendant", item.id);
  item.scrollIntoView({ block: "nearest", behavior: "instant" });
}
function refresh() {
  const matches = results(window.BLOG_POSTS_INDEX, input.value);
  input.removeAttribute("aria-activedescendant");
  list.replaceChildren();
  for (const [i, post] of matches.entries()) {
    const row = document.createElement("a");
    row.href = new URL(post.url, root);
    row.id = "match-" + i;
    row.role = "option";
    row.tabIndex = -1;
    row.textContent = post.title;
    const category = document.createElement("small");
    category.textContent = post.category;
    row.append(category);
    list.append(row);
  }
  if (!matches.length) list.textContent = "没有匹配的文章";
  select(0);
}
function toggle() {
  if (dialog.open) return dialog.close();
  dialog.showModal();
  input.value = "";
  input.focus();
  refresh();
}
button?.addEventListener("click", toggle);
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
    const link = list.children[selected];
    if (link) {
      dialog.close();
      location.assign(link.href);
    }
  }
});
