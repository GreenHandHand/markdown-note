import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { outputPath, installOutput } from "./output.mjs";
import { validateOutput, validatePages } from "./validate.mjs";
import { esc } from "../web/matching.js";
import { loadPublishedNotes } from "./content.mjs";
import { createAssetResolver } from "./assets.mjs";
import { analyzePublishedNotes } from "./analyzer.mjs";
import { exportPublishedNotesViaObsidian } from "./exporter.mjs";
import { postprocessExportedSite } from "./postprocess.mjs";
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
const formatInlineCode = (text) => esc(text).replace(/`([^`]+)`/g, "<code>$1</code>");

function renderAboutSectionBody(sec, linksHtml) {
  const paragraph = (text) =>
    `<p>${formatInlineCode(text).replace(/\[([^\]]+)\]\(rss\.xml\)/g, '<a href="rss.xml">$1</a>')}</p>`;
  const parts = (sec.paragraphs || []).map(paragraph);
  if (Array.isArray(sec.items)) {
    parts.push(`<ul>${sec.items.map((i) => `<li>${formatInlineCode(i)}</li>`).join("")}</ul>`);
  }
  if (sec.content) parts.push(paragraph(sec.content));
  if (sec.show_links && linksHtml) parts.push(`<div class="hero-links">${linksHtml}</div>`);
  return parts.join("");
}

function renderHead(config, title, prefix, description) {
  return fillTemplate(readTemplate("head.html"), {
    ROOT: prefix,
    SITE_TITLE: esc(config.site_title),
    PAGE_TITLE: esc(title),
    BIO_PLAIN: esc(description),
  });
}

export function renderHome(config) {
  const linksHtml = (config.links || []).map((l) => renderLink(l.url, `${l.label} ↗`)).join("");
  return fillTemplate(readTemplate("index.html"), {
    HEAD: renderHead(config, config.site_title, "", config.bio),
    AUTHOR: esc(config.author),
    GRAPH: readTemplate("graph.svg"),
    SITE_TITLE: esc(config.site_title),
    BIO_HTML: formatInlineCode(config.bio),
    CURRENT_YEAR: String(new Date().getFullYear()),
    HERO_LINKS_HTML: linksHtml,
    ABOUT_HTML: (config.about_sections || [])
      .map((sec) => `<div class="colophon-sec"><h2>${esc(sec.title)}</h2>${renderAboutSectionBody(sec, linksHtml)}</div>`)
      .join(""),
  });
}

function renderNotice(config, { root, heading, message, title, nav }) {
  return fillTemplate(readTemplate("404.html"), {
    HEAD: renderHead(config, `${title} · ${config.site_title}`, esc(root), message),
    AUTHOR: esc(config.author),
    ROOT: esc(root),
    HEADING: heading,
    MESSAGE: message,
    NAV: nav,
  });
}

export function renderUnpublished(config) {
  return renderNotice(config, {
    root: "", title: "暂未发布", heading: "404?・ࡇ・",
    message: "你没有点错链接，我还没写完 XD",
    nav: readTemplate("unpublished.html").trim(),
  });
}

function renderNotFound(config) {
  // A 404 may be served at any depth under the Pages project path.
  const root = new URL(config.site_url).pathname.replace(/\/+$/, "") + "/";
  return renderNotice(config, {
    root, title: "404", heading: "404!",
    message: "这次是真的没找到。",
    nav: renderLink(root + "index.html", "← 返回首页"),
  });
}

function writeShell(outDir, posts, config) {
  const assetsDir = path.join(outDir, "assets");
  fs.mkdirSync(assetsDir, { recursive: true });
  for (const file of [
    "theme.css",
    "home.css",
    "preferences.js",
    "matching.js",
    "search.js",
    "home.js",
  ]) {
    fs.copyFileSync(path.join(blogRoot, "web", file), path.join(assetsDir, file));
  }
  fs.writeFileSync(
    path.join(assetsDir, "posts.js"),
    `window.BLOG_POSTS_INDEX = ${JSON.stringify(posts).replaceAll("<", "\\u003c")};\n`,
  );
  fs.writeFileSync(path.join(outDir, "index.html"), renderHome(config));
  fs.writeFileSync(path.join(outDir, "unpublished.html"), renderUnpublished(config));
  fs.writeFileSync(path.join(outDir, "404.html"), renderNotFound(config));

  const base = config.site_url.replace(/\/+$/, "") + "/";
  const items = posts.slice(0, 30).map((p) => {
    const stableRel = p.permalink || p.url;
    const url = esc(base + stableRel);
    return (
      `<item><title>${esc(p.title)}</title>` +
      `<link>${url}</link><guid>${url}</guid>` +
      `<category>${esc(p.category)}</category>` +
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
      `<language>zh-CN</language>` +
      items.join("") +
      `</channel></rss>`,
  );
  fs.writeFileSync(path.join(outDir, ".nojekyll"), "");
}

export const fingerprint = (value) => createHash("sha256").update(JSON.stringify(value)).digest("hex");

export function buildManifestPayload(analysis, headSha = "") {
  return {
    version: 2,
    generatedAt: new Date().toISOString(),
    headSha,
    configHash: fingerprint(analysis.config),
    notes: analysis.notes.map((n) => ({
      slug: n.slug,
      signature: n.signature,
      exportUrl: n.post.url,
      post: {
        slug: n.post.slug,
        title: n.post.title,
        date: n.post.date,
        category: n.post.category,
        permalink: n.post.permalink,
      },
    })),
    referencedAssets: Object.fromEntries(
      [...analysis.referencedAssets].map(([key, hash]) => [fingerprint(key), hash]).sort(([a], [b]) => a.localeCompare(b)),
    ),
  };
}

export function manifestToBaseline(manifest) {
  if (!manifest || typeof manifest !== "object") return null;
  return {
    configHash: manifest.configHash || fingerprint(manifest.config || {}),
    hashedAssets: manifest.version === 2,
    notes: (manifest.notes || []).map((n) => ({
      slug: n.slug,
      signature: n.signature,
      exportUrl: n.exportUrl,
      post: n.post || { title: n.title || n.slug },
    })),
    referencedAssets: new Map(Object.entries(manifest.referencedAssets || {})),
  };
}

export function checkPageLinks({ config }) {
  const pages = new Map([
    ["index.html", renderHome(config)],
    ["unpublished.html", renderUnpublished(config)],
    ["404.html", renderNotFound(config)],
  ]);
  return validatePages(pages, (file) => file === "rss.xml" || file.startsWith("assets/"), config.site_url);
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
  const notes = analyzePublishedNotes(publishedRecords, config, assetResolver);
  const posts = notes.map((n) => n.post);
  for (const n of notes) {
    for (const item of n.diagnostics.hiddenLinks) warnings.push(n.key + " · " + item);
  }
  if (new Set(posts.map((p) => p.slug)).size !== notes.length) {
    throw new Error("生成的文章 slug 发生冲突");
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
  cacheDir = path.join(blogRoot, ".export-cache"),
  skipExport = false,
  forceFullExport = false,
  previousManifest = null,
  headSha = "",
  exportPosts = null,
  quiet = false,
}) {
  outDir = outputPath(outDir);
  const analysis = await analyzeSite({ reader, config, patchesDir });
  const blockers = analysis.notes.flatMap((note) =>
    [...note.diagnostics.brokenRefs, ...note.diagnostics.formulaWarnings]
      .filter((msg) => !/^(?:缺失章节锚点|缺失公式编号|缺失脚注定义|重复脚注定义) · /.test(msg))
      .map((msg) => `${note.key} · ${msg}`),
  );
  if (blockers.length) throw Error("发布内容检查失败\n" + blockers.join("\n"));
  const parentDir = path.dirname(outDir);
  fs.mkdirSync(parentDir, { recursive: true });
  const stagingDir = fs.mkdtempSync(path.join(parentDir, ".build-"));
  let batch;
  try {
    const stagingPostsDir = path.join(stagingDir, "posts");
    let extraMathJaxCss = "";
    if (exportPosts) {
      await exportPosts({
        targetPostsDir: stagingPostsDir,
        notes: analysis.notes,
        config,
      });
    } else if (analysis.notes.length > 0) {
      batch = await exportPublishedNotesViaObsidian({
        vaultRoot: reader.root || vaultRoot,
        cacheDir,
        targetPostsDir: stagingPostsDir,
        notes: analysis.notes,
        config,
        referencedAssets: analysis.referencedAssets,
        skipExport,
        forceFullExport,
        quiet,
      });
      extraMathJaxCss = batch.css;
    } else {
      fs.mkdirSync(path.join(stagingPostsDir, "site-lib"), { recursive: true });
      fs.writeFileSync(
        path.join(stagingPostsDir, "site-lib", "metadata.json"),
        JSON.stringify({ webpages: {}, shownInTree: [], allFiles: [], attachments: [] }),
      );
    }

    // Drop pre-analysis link diagnostics on notes before postprocess repopulates from real exported HTML,
    // while retaining asset & duplicate-footnote diagnostics discovered from source.
    for (const n of analysis.notes) {
      n.diagnostics.unselectedLinks.clear();
      n.diagnostics.hiddenLinks.clear();
      for (const item of [...n.diagnostics.brokenRefs]) {
        if (item.startsWith("缺失章节锚点") || item.startsWith("缺失公式编号")) {
          n.diagnostics.brokenRefs.delete(item);
        }
      }
    }

    postprocessExportedSite({
      stagingDir,
      blogRoot,
      notes: analysis.notes,
      config,
      extraMathJaxCss,
      previousManifest,
      appliedPatches: analysis.appliedPatches,
      referencedAssets: analysis.referencedAssets,
      quiet,
    });

    // Refresh aggregated warnings & brokenRefs after HTML post-processing
    const baseWarnings = analysis.warnings.filter((w) => !w.includes("未公开双链缺少别名"));
    for (const n of analysis.notes) {
      for (const item of n.diagnostics.hiddenLinks) baseWarnings.push(n.key + " · " + item);
    }
    analysis.warnings = baseWarnings;
    analysis.brokenRefs = analysis.notes.flatMap((n) =>
      [...n.diagnostics.brokenRefs, ...n.diagnostics.formulaWarnings].map(
        (msg) => `${n.post.title} (${n.key}): ${msg}`,
      ),
    );
    analysis.unselectedLinks = analysis.notes.flatMap((n) =>
      [...n.diagnostics.unselectedLinks].map((msg) => `${n.post.title}: ${msg}`),
    );

    if (!quiet) {
      console.log(`[3/3] 正在生成主页、RSS 订阅源与静态完整性校验 (共 ${analysis.posts.length} 篇文章)...`);
    }
    writeShell(stagingDir, analysis.posts, config);
    fs.writeFileSync(
      path.join(stagingDir, "manifest.json"),
      JSON.stringify(buildManifestPayload(analysis, headSha), null, 2) + "\n",
      "utf8",
    );

    validateOutput(stagingDir, config.site_url);
    batch?.commit?.();
    installOutput(stagingDir, outDir);
  } catch (error) {
    batch?.discard?.();
    fs.rmSync(stagingDir, { recursive: true, force: true });
    throw error;
  }
  return analysis;
}
