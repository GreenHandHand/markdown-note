import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { outputPath, installOutput } from "./output.mjs";
import { validateOutput, validatePages } from "./validate.mjs";
import { esc } from "../web/matching.js";
import { loadPublishedNotes } from "./content.mjs";
import { createAssetResolver } from "./assets.mjs";
import { renderNotes } from "./markdown.mjs";
import { loadAndVerifyPatches } from "../patches/index.mjs";
export const blogRoot = fileURLToPath(new URL("../", import.meta.url));
export const vaultRoot = path.resolve(blogRoot, "..");
export function loadConfig(configPath = path.join(blogRoot, "site.config.json")) {
  return JSON.parse(fs.readFileSync(configPath, "utf8"));
}
const readTemplate = (name) => fs.readFileSync(path.join(blogRoot, "templates", name), "utf8");
function fillTemplate(text, fields) {
  return text.replace(/\{\{([A-Z_]+)\}\}/g, (_, key) => {
    if (!Object.hasOwn(fields, key)) throw new Error(`未知模板字段: ${key}`);
    return fields[key];
  });
}
const renderLink = (url, label) => `<a href="${esc(url)}">${esc(label)}</a>`;
function renderHead(config, title, prefix, description) {
  return fillTemplate(readTemplate("head.html"), {
    ROOT: prefix,
    SITE_TITLE: esc(config.site_title),
    PAGE_TITLE: esc(title),
    BIO_PLAIN: esc(description),
  });
}
function renderHome(config) {
  return fillTemplate(readTemplate("index.html"), {
    HEAD: renderHead(config, config.site_title, "", config.bio),
    AUTHOR: esc(config.author),
    GRAPH: readTemplate("graph.svg"),
    SITE_TITLE: esc(config.site_title),
    BIO_HTML: esc(config.bio),
    CURRENT_YEAR: String(new Date().getFullYear()),
    HERO_LINKS_HTML: (config.links || []).map((l) => renderLink(l.url, `${l.label} ↗`)).join(""),
    ABOUT_HTML: (config.about_sections || [])
      .map(
        (sec) =>
          `<div class="colophon-sec"><h2>${esc(sec.title)}</h2>` +
          (sec.items
            ? `<ul>${sec.items.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>`
            : `<p>${esc(sec.content)}</p>`) +
          `</div>`,
      )
      .join(""),
  });
}
function renderUnpublished(config) {
  return fillTemplate(readTemplate("unpublished.html"), {
    HEAD: renderHead(config, `暂未发布 · ${config.site_title}`, "", "这篇笔记还在整理中。"),
    AUTHOR: esc(config.author),
  });
}
function writeShell(outDir, posts, config) {
  const assetsDir = path.join(outDir, "assets");
  fs.mkdirSync(assetsDir, { recursive: true });
  for (const file of [
    "theme.css",
    "home.css",
    "reader.css",
    "preferences.js",
    "matching.js",
    "search.js",
    "home.js",
    "reader.js",
  ]) {
    fs.copyFileSync(path.join(blogRoot, "web", file), path.join(assetsDir, file));
  }
  fs.writeFileSync(
    path.join(assetsDir, "posts.js"),
    `window.BLOG_POSTS_INDEX = ${JSON.stringify(posts).replaceAll("<", "\\u003c")};\n`,
  );
  const indexHtml = renderHome(config);
  fs.writeFileSync(path.join(outDir, "index.html"), indexHtml);
  fs.writeFileSync(path.join(outDir, "unpublished.html"), renderUnpublished(config));
  const base = config.site_url.replace(/\/+$/, "") + "/";
  const items = posts.slice(0, 30).map((p) => {
    const url = esc(base + p.url);
    return (
      `<item><title>${esc(p.title)}</title>` +
      `<link>${url}</link><guid>${url}</guid>` +
      `<pubDate>${new Date(p.date).toUTCString()}</pubDate>` +
      `<description>${esc(p.summary)}</description></item>`
    );
  });
  fs.writeFileSync(
    path.join(outDir, "rss.xml"),
    `<?xml version="1.0" encoding="UTF-8"?>` +
      `<rss version="2.0"><channel>` +
      `<title>${esc(config.site_title)}</title>` +
      `<link>${esc(base)}</link>` +
      `<description>${esc(config.bio)}</description>` +
      items.join("") +
      `</channel></rss>`,
  );
  fs.writeFileSync(path.join(outDir, ".nojekyll"), "");
}
const hasMermaid = (note) => /<code class="language-mermaid">/i.test(note.html);

function renderArticleHtml(note, prev, next, notes, config) {
  const p = note.post;
  const catLink =
    `<a class="meta-cat" href="../index.html?cat=${encodeURIComponent(p.category)}#archive">${esc(p.category)}</a>`;
  const navCard = (item, kind) => {
    if (!item) return "<div></div>";
    const label =
      kind === "prev"
        ? `← 上一篇 · ${esc(item.category)}`
        : `${esc(item.category)} · 下一篇 →`;
    return (
      `<a class="blog-pn-link ${kind}" href="${esc(path.posix.basename(item.url))}">` +
      `<span class="blog-pn-label">${label}</span>` +
      `<span class="blog-pn-title">${esc(item.title)}</span></a>`
    );
  };
  const incoming = notes.filter((other) => other.outbound.has(p)).map((other) => other.post);
  const related = [...new Set([...note.outbound, ...incoming])];
  const tagsHtml = p.tags?.length
    ? `<div class="blog-article-tags">${p.tags.map((t) => `<span>#${esc(t)}</span>`).join("")}</div>`
    : "";
  const proseClass = ["prose", ...(note.cssClasses || [])].join(" ");
  const g = config.giscus;
  let comments = "";
  if (note.comments && g?.enabled && g.repo && g.repo_id && g.category_id) {
    const settings = {
      repo: g.repo, "repo-id": g.repo_id, category: g.category, "category-id": g.category_id,
      mapping: g.mapping || "specific", term: note.term, strict: g.strict ?? "0",
      "reactions-enabled": g.reactions_enabled ?? "1", "input-position": g.input_position || "top",
      lang: g.lang || "zh-CN", "theme-light": g.theme_light || "light", "theme-dark": g.theme_dark || "dark",
    };
    const attrs = Object.entries(settings).map(([key, val]) => `data-${key}="${esc(val)}"`);
    comments = `<section class="blog-comments-section"><div class="blog-comments-header"><span class="blog-comments-title">评论</span></div><div class="giscus" ${attrs.join(" ")}></div></section>`;
  }
  return fillTemplate(readTemplate("reader.html"), {
    HEAD: renderHead(config, `${p.title} · ${config.author}`, "../", p.summary),
    DIAGRAMS: hasMermaid(note)
      ? '<script defer src="../assets/mermaid.min.js"></script>'
      : "",
    AUTHOR: esc(config.author),
    SLUG: esc(p.slug),
    TITLE: esc(p.title),
    CATEGORY: catLink,
    DATE: p.date,
    WORDS: p.word_count.toLocaleString("en-US"),
    TIME: String(p.read_min),
    TAGS: tagsHtml,
    PROSE_CLASS: esc(proseClass),
    BODY: note.html,
    COMMENTS: comments,
    TOC: note.toc
      .map((h) => `<li class="toc-item ${h.level}">${renderLink("#" + encodeURIComponent(h.id), h.text)}</li>`)
      .join(""),
    RELATED: related.length
      ? `<section class="related"><h3>关联笔记</h3><div class="related-links">${related.map((o) => renderLink(path.posix.basename(o.url), o.title)).join("")}</div></section>`
      : "",
    PREV: navCard(prev, "prev"),
    NEXT: navCard(next, "next"),
  });
}
// The read-only check runs the same templates as the on-disk build.
export function checkPageLinks({ config, posts, notes }) {
  const pages = new Map([
    ["index.html", renderHome(config)],
    ["unpublished.html", renderUnpublished(config)],
  ]);
  notes.forEach((note, i) => pages.set(note.post.url,
    renderArticleHtml(note, posts[i - 1], posts[i + 1], notes, config)));
  // Assets are verified against the staging directory after copying.
  return validatePages(pages, file => file === "rss.xml" || file.startsWith("assets/"));
}

export async function analyzeSite({
  reader,
  config = loadConfig(),
  patchesDir = path.join(blogRoot, "patches"),
}) {
  const appliedPatches = await loadAndVerifyPatches(patchesDir, { config });
  const warnings = [];
  const publishedRecords = loadPublishedNotes(reader, warnings);
  const assetResolver = createAssetResolver(reader);
  const notes = renderNotes(publishedRecords, config, assetResolver);
  const posts = notes.map((n) => n.post);
  for (const n of notes) {
    for (const item of n.diagnostics.hiddenLinks) warnings.push(n.key + " · " + item);
  }
  if (new Set(posts.map((p) => p.url)).size !== notes.length) {
    throw new Error("生成的文章 URL 发生冲突");
  }
  const brokenRefs = notes.flatMap((n) =>
    [...n.diagnostics.brokenRefs, ...n.diagnostics.formulaWarnings].map(
      (msg) => `${n.post.title} (${n.key}): ${msg}`,
    ),
  );
  const unselectedLinks = notes.flatMap((n) =>
    [...n.diagnostics.unselectedLinks].map((msg) => `${n.post.title}: ${msg}`),
  );
  return {
    config,
    warnings,
    appliedPatches,
    notes,
    posts,
    assetResolver,
    referencedAssets: assetResolver.getReferencedMap(),
    brokenRefs,
    unselectedLinks,
  };
}
export async function buildSite({
  outDir,
  reader,
  config = loadConfig(),
  patchesDir = path.join(blogRoot, "patches"),
}) {
  outDir = outputPath(outDir);
  const analysis = await analyzeSite({ reader, config, patchesDir });
  const parentDir = path.dirname(outDir);
  fs.mkdirSync(parentDir, { recursive: true });
  const stagingDir = fs.mkdtempSync(path.join(parentDir, ".build-"));
  try {
    writeShell(stagingDir, analysis.posts, config);
    if (analysis.notes.some(hasMermaid)) {
      const mermaid = path.join(blogRoot, "node_modules/mermaid");
      fs.copyFileSync(path.join(mermaid, "dist/mermaid.min.js"), path.join(stagingDir, "assets/mermaid.min.js"));
      fs.copyFileSync(path.join(mermaid, "LICENSE"), path.join(stagingDir, "assets/mermaid-license.txt"));
    }
    analysis.assetResolver.emitAssets(stagingDir);
    const katexDist = path.join(blogRoot, "node_modules/katex/dist");
    fs.copyFileSync(
      path.join(katexDist, "katex.min.css"),
      path.join(stagingDir, "assets/katex.min.css"),
    );
    fs.cpSync(path.join(katexDist, "fonts"), path.join(stagingDir, "assets/fonts"), {
      recursive: true,
    });
    fs.copyFileSync(
      path.join(blogRoot, "node_modules/katex/LICENSE"),
      path.join(stagingDir, "assets/katex-license.txt"),
    );
    fs.mkdirSync(path.join(stagingDir, "posts"), { recursive: true });
    analysis.notes.forEach((note, idx) => {
      const html = renderArticleHtml(
        note,
        analysis.posts[idx - 1],
        analysis.posts[idx + 1],
        analysis.notes,
        config,
      );
      fs.writeFileSync(path.join(stagingDir, note.post.url), html, { flag: "wx" });
    });
    validateOutput(stagingDir);
    installOutput(stagingDir, outDir);
  } catch (error) {
    fs.rmSync(stagingDir, { recursive: true, force: true });
    throw error;
  }
  return analysis;
}
