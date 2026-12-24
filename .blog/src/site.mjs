import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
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
  const indexHtml = fillTemplate(readTemplate("index.html"), {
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
  fs.writeFileSync(path.join(outDir, "index.html"), indexHtml);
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
function renderArticleHtml(note, prev, next, notes, config) {
  const p = note.post;
  const catLink = renderLink(
    `../index.html?cat=${encodeURIComponent(p.category)}#archive`,
    p.category,
  );
  const nav = (item, label) =>
    item ? renderLink(path.posix.basename(item.url), `${label} · ${item.title}`) : "<span></span>";
  const incoming = notes.filter((other) => other.outbound.has(p)).map((other) => other.post);
  const related = [...new Set([...note.outbound, ...incoming])];
  const g = config.giscus;
  const comments =
    note.comments && g?.enabled && g.repo_id && g.category_id
      ? `<div class="giscus" data-repo="${esc(g.repo)}" data-repo-id="${esc(g.repo_id)}" data-category="${esc(g.category)}" data-category-id="${esc(g.category_id)}" data-term="${esc(note.term)}"></div>`
      : "";
  return fillTemplate(readTemplate("reader.html"), {
    HEAD: renderHead(config, `${p.title} · ${config.author}`, "../", p.summary),
    AUTHOR: esc(config.author),
    TITLE: esc(p.title),
    CATEGORY: catLink,
    DATE: p.date,
    TIME: String(p.read_min),
    BODY: note.html,
    COMMENTS: comments,
    TOC: note.toc
      .map((h) => `<li class="${h.level}">${renderLink("#" + encodeURIComponent(h.id), h.text)}</li>`)
      .join(""),
    RELATED: related.length
      ? `<section class="related"><h3>关联笔记</h3>${related.map((o) => renderLink(path.posix.basename(o.url), o.title)).join("")}</section>`
      : "",
    PREV: nav(prev, "← 上一篇"),
    NEXT: nav(next, "下一篇 →"),
  });
}
export async function analyzeSite({
  reader,
  config = loadConfig(),
  patchesDir = path.join(blogRoot, "patches"),
}) {
  const appliedPatches = await loadAndVerifyPatches(patchesDir, { config });
  const publishedRecords = loadPublishedNotes(reader);
  const assetResolver = createAssetResolver(reader);
  const notes = renderNotes(publishedRecords, config, assetResolver);
  const posts = notes.map((n) => n.post);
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
  const analysis = await analyzeSite({ reader, config, patchesDir });
  const parentDir = path.dirname(outDir);
  fs.mkdirSync(parentDir, { recursive: true });
  const stagingDir = fs.mkdtempSync(path.join(parentDir, ".build-"));
  try {
    writeShell(stagingDir, analysis.posts, config);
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
    fs.rmSync(outDir, { recursive: true, force: true });
    fs.renameSync(stagingDir, outDir);
  } catch (error) {
    fs.rmSync(stagingDir, { recursive: true, force: true });
    throw error;
  }
  return analysis;
}
