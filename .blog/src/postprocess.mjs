import { pruneExport, publicMetadata } from "./public-export.mjs";
import { inventory } from "./output.mjs";
import { unescapeHtml } from "./entities.mjs";
import { patchWebpageRuntimeScripts } from "../patches/runtime.mjs";
import { MJX_STYLE_RE, buildUnifiedMathJaxCss, repairEquationCitations, injectBlockReferenceIds } from "../patches/native-markup.mjs";
export * from "../patches/native-markup.mjs";
import fs from "node:fs";
import path from "node:path";
import { esc, compareTopicPosts } from "../web/matching.js";

const HEAD_INJECT_RE = /<!-- BLOG-HEAD-START -->[\s\S]*?<!-- BLOG-HEAD-END -->/g;
const NAV_INJECT_RE = /<!-- BLOG-NAV-START -->[\s\S]*?<!-- BLOG-NAV-END -->/g;
const MASTHEAD_INJECT_RE = /<!-- BLOG-MASTHEAD-START -->[\s\S]*?<!-- BLOG-MASTHEAD-END -->/g;
const PREVNEXT_INJECT_RE = /<!-- BLOG-PREVNEXT-START -->[\s\S]*?<!-- BLOG-PREVNEXT-END -->/g;
const COMMENTS_INJECT_RE = /<!-- BLOG-COMMENTS-START -->[\s\S]*?<!-- BLOG-COMMENTS-END -->/g;
function stripTags(htmlStr) {
  return unescapeHtml(String(htmlStr ?? "").replace(/<[^>]+>/g, "")).trim();
}

function encodePosixUrl(relPosix) {
  return relPosix
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

const normalizeHeadingToken = (s) =>
  String(s ?? "")
    .trim()
    .replace(/_\d+$/, "")
    .replace(/[\s_]+/g, "")
    .replace(/[?？!！:：,，.。()（）`*_~]/g, "")
    .toLowerCase();

export function buildPageAnchorIndex(htmlText) {
  const exact = new Set();
  const byNorm = new Map();
  for (const [tag] of htmlText.matchAll(/<[a-z][^>]*>/gi)) {
    const idAttr = tag.match(/\sid="([^"]*)"/i)?.[1];
    const dhAttr = tag.match(/\sdata-heading="([^"]*)"/i)?.[1];
    const id = idAttr ? unescapeHtml(idAttr) : "";
    const dh = dhAttr ? unescapeHtml(dhAttr) : "";
    if (id) {
      exact.add(id);
      const nId = normalizeHeadingToken(id);
      if (nId && !byNorm.has(nId)) byNorm.set(nId, id);
    }
    if (id && dh) {
      const nDh = normalizeHeadingToken(dh);
      if (nDh && !byNorm.has(nDh)) byNorm.set(nDh, id);
    }
  }
  return {
    exact,
    resolve(rawHash) {
      if (!rawHash) return "";
      if (exact.has(rawHash)) return rawHash;
      const tail = rawHash.includes("#") ? rawHash.split("#").at(-1).trim() : rawHash;
      if (exact.has(tail)) return tail;
      const norm = normalizeHeadingToken(tail);
      if (!norm) return null;
      if (byNorm.has(norm)) return byNorm.get(norm);
      const stripped = norm.replace(/算法$/, "");
      if (stripped) {
        for (const [k, v] of byNorm.entries()) {
          if (k.replace(/算法$/, "") === stripped) return v;
        }
      }
      return null;
    },
  };
}

/**
 * Collect explicit aliases authored in Markdown (`[[target|alias]]` / `[alias](target)`)
 * so aliased links to unpublished notes preserve their intentional prose label,
 * whereas bare `[[private-note]]` links never leak private filenames.
 */
export function collectExplicitAliases(rawBody, target = null) {
  const aliases = new Set();
  const normalize = (value) => value.split("#")[0].trim().replace(/\.(md|html)$/i, "")
    .replace(/\s+/g, "-").normalize("NFC").toLowerCase();
  const matches = (value) => !target || normalize(value) === normalize(target) ||
    (!value.includes("/") && normalize(value) === path.posix.basename(normalize(target)));
  if (!rawBody) return aliases;
  for (const m of rawBody.matchAll(/(?<!!)\[\[([^\[\]\n]+)\]\]/g)) {
    const parts = m[1].split(/\\?\|/);
    if (parts.length > 1) {
      const alias = parts
        .slice(1)
        .find((s) => !/^(?:inline|center|inilne|\d+(?:x\d+)?)$/.test(s.trim()));
      if (alias?.trim() && matches(parts[0])) aliases.add(alias.trim());
    }
  }
  for (const m of rawBody.matchAll(/(?<!!)\[([^\]]+)\]\(([^)\n]+)\)/g)) {
    if (!/^(?:https?:|mailto:)/i.test(m[2].trim()) && m[1].trim()) {
      if (matches(m[2])) aliases.add(m[1].trim());
    }
  }
  return aliases;
}

export function sanitizeAndResolveHtmlLinks({
  htmlText,
  expRel,
  rawBody,
  publishedExportMap,
  existingPostsFiles,
  anchorIndexes,
  publicLabels = {},
  diagnostics = null,
}) {

  return htmlText.replace(/<a\b([^>]*)>([\s\S]*?)<\/a>/gi, (full, attrs, innerHtml) => {
    const hrefAttr = attrs.match(/\shref="([^"]*)"/i)?.[1];
    if (!hrefAttr) return full;
    const rawHref = unescapeHtml(hrefAttr).trim();
    if (!rawHref || /^(?:[a-z][\w+.-]*:|\/\/)/i.test(rawHref)) return full;

    // Leave header/footer/nav links to ../index.html, ../rss.xml, ../unpublished.html untouched
    if (rawHref.startsWith("../")) return full;

    // Same-page bare #hash (e.g. footnote #fn-1 or TOC)
    if (rawHref.startsWith("#")) {
      let decodedHash;
      try { decodedHash = decodeURIComponent(rawHref.slice(1)); } catch { return innerHtml; }
      const selfIdx = anchorIndexes.get(expRel);
      const resolved = selfIdx ? selfIdx.resolve(decodedHash) : decodedHash;
      if (!resolved) {
        diagnostics?.brokenRefs?.add(`缺失章节锚点 · #${decodedHash}`);
        return innerHtml;
      }
      if (resolved === decodedHash) return full;
      return `<a${attrs.replace(/\shref="[^"]*"/i, ` href="#${esc(encodeURIComponent(resolved))}"`)}>${innerHtml}</a>`;
    }

    const qSplit = rawHref.split("#");
    const pathPartRaw = qSplit[0].split("?")[0];
    const hashRaw = qSplit.length > 1 ? qSplit.slice(1).join("#") : "";
    let decodedPath;
    let decodedHash;
    try {
      decodedPath = decodeURIComponent(pathPartRaw);
    } catch {
      decodedPath = pathPartRaw;
    }
    try {
      decodedHash = hashRaw ? decodeURIComponent(hashRaw) : "";
    } catch {
      decodedHash = hashRaw;
    }

    const targetExpRel =
      publishedExportMap.get(decodedPath) || publishedExportMap.get(decodedPath.toLowerCase()) || null;

    if (targetExpRel) {
      let hashSuffix = "";
      if (decodedHash) {
        const targetIdx = anchorIndexes.get(targetExpRel);
        const resolvedId = targetIdx ? targetIdx.resolve(decodedHash) : decodedHash;
        if (resolvedId) {
          hashSuffix = `#${resolvedId.replace(/ /g, "%20")}`;
        } else {
          diagnostics?.brokenRefs?.add(`缺失章节锚点 · ${targetExpRel}#${decodedHash}`);
          if (targetExpRel === expRel) return innerHtml;
        }
      }
      const nextHref = `${targetExpRel.replace(/ /g, "%20")}${hashSuffix}`;
      const nextAttrs = attrs.replace(/\shref="[^"]*"/i, ` href="${esc(nextHref)}"`);
      return `<a${nextAttrs}>${innerHtml}</a>`;
    }

    // Non-HTML exported attachment inside posts/ (e.g. downloadable PDF/image)
    if (!/\.html$/i.test(decodedPath) && existingPostsFiles.has(decodedPath)) {
      return full;
    }

    // Target is an UNPUBLISHED note! Scrub private attributes and rewrite to ../unpublished.html.
    const dataHrefAttr = attrs.match(/\sdata-href="([^"]*)"/i)?.[1];
    const dataHref = dataHrefAttr ? unescapeHtml(dataHrefAttr).trim() : "";
    const targetName = path.posix
      .basename((dataHref || decodedPath).split("#")[0])
      .replace(/\.(?:md|html)$/i, "");
    if (targetName) diagnostics?.unselectedLinks?.add(`未收录双链 · ${targetName}`);

    const visibleText = stripTags(innerHtml);
    let safeLabel = "";
    if (dataHref && Object.hasOwn(publicLabels, dataHref)) {
      safeLabel = publicLabels[dataHref];
    } else if (collectExplicitAliases(rawBody, dataHref || decodedPath).has(visibleText)) {
      safeLabel = visibleText;
    } else {
      const cleanKey = dataHref || decodedPath.replace(/\.html$/i, "");
      if (Object.hasOwn(publicLabels, cleanKey)) {
        safeLabel = publicLabels[cleanKey];
      } else {
        diagnostics?.hiddenLinks?.add(`未公开双链缺少别名 · ${cleanKey}`);
        safeLabel = "相关笔记";
      }
    }

    return `<a class="blog-unpublished-link unpublished" href="../unpublished.html" title="暂未发布">${esc(safeLabel)}</a>`;
  });
}

function renderPermalinkRedirectStub(fromRelUnderDist, targetUrlUnderDist, title) {
  const fromDir = path.posix.dirname(fromRelUnderDist);
  const relTarget = encodePosixUrl(
    path.posix.relative(fromDir, decodeURIComponent(targetUrlUnderDist)),
  );
  const safeTitle = esc(title);
  const safeHref = esc(relTarget);
  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>${safeTitle}</title>
  <meta name="robots" content="noindex" />
  <link rel="canonical" href="${safeHref}" />
  <meta http-equiv="refresh" content="0; url=${safeHref}" />
  <script>location.replace(${JSON.stringify(relTarget)} + location.hash);</script>
</head>
<body>
  <p><a href="${safeHref}">${safeTitle}</a></p>
</body>
</html>
`;
}

export function postprocessExportedSite({
  stagingDir,
  blogRoot,
  notes,
  config,
  extraMathJaxCss = "",
  previousManifest = null,
  buildVer = String(Math.floor(Date.now() / 1000)),
  appliedPatches = [],
  referencedAssets = new Map(),
  quiet = false,
}) {
  const postsDir = path.join(stagingDir, "posts");
  inventory(postsDir);
  const siteLibDir = path.join(postsDir, "site-lib");
  const metaPath = path.join(siteLibDir, "metadata.json");
  if (!fs.existsSync(metaPath)) {
    throw new Error(`导出目录缺少 site-lib/metadata.json: ${metaPath}`);
  }

  fs.mkdirSync(path.join(siteLibDir, "styles"), { recursive: true });
  fs.mkdirSync(path.join(siteLibDir, "scripts"), { recursive: true });
  fs.mkdirSync(path.join(siteLibDir, "html"), { recursive: true });
  fs.copyFileSync(
    path.join(blogRoot, "templates", "blog-modern-override.css"),
    path.join(siteLibDir, "styles", "blog-modern-override.css"),
  );
  fs.copyFileSync(
    path.join(blogRoot, "templates", "blog-enhance.js"),
    path.join(siteLibDir, "scripts", "blog-enhance.js"),
  );
  const customHeadInc = path.join(siteLibDir, "html", "custom-head-content-content.html");
  fs.writeFileSync(customHeadInc, "", "utf8");

  const exportMeta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
  const sourceToExport = new Map();
  for (const [expKey, info] of Object.entries(exportMeta.webpages || {})) {
    if (info?.sourcePath) {
      if (sourceToExport.has(info.sourcePath.normalize("NFC"))) throw Error("重复导出源文件");
      sourceToExport.set(info.sourcePath.normalize("NFC"), {
        ...info,
        exportPath: (info.exportPath || expKey).normalize("NFC"),
      });
    }
  }

  // Bind each published note strictly to its exported HTML file
  const publishedExportMap = new Map();
  for (const note of notes) {
    const info = sourceToExport.get(note.key.normalize("NFC"));
    if (!info) {
      throw new Error(`Obsidian 导出结果缺少已发布文章: ${note.key}（请运行全量导出重试）`);
    }
    const expRel = info.exportPath.replaceAll("\\", "/");
    if (!expRel.endsWith(".html") || /[?#:]/.test(expRel) ||
        expRel.split("/").some((part) => !part || part.startsWith(".")) ||
        expRel.startsWith("site-lib/") || publishedExportMap.has(expRel.toLowerCase()) ||
        exportMeta.webpages[expRel]?.sourcePath?.normalize("NFC") !== note.key.normalize("NFC")) {
      throw Error("非法或冲突的导出路径 " + expRel);
    }
    const htmlFile = path.join(postsDir, expRel);
    if (!fs.existsSync(htmlFile)) {
      throw new Error(`导出 HTML 文件不存在: posts/${expRel}`);
    }
    note.exportRel = expRel;
    note.htmlFile = htmlFile;
    note.post.url = `posts/${encodePosixUrl(expRel)}`;
    note.post.permalink = `posts/${note.slug}.html`;
    publishedExportMap.set(expRel, expRel);
    publishedExportMap.set(expRel.toLowerCase(), expRel);
  }

  const publishedExportSet = new Set(notes.map((n) => n.exportRel));

  const existingPostsFiles = pruneExport(postsDir, exportMeta, publishedExportSet, referencedAssets);

  if (!quiet) {
    console.log("[2/3] 正在合并全量 MathJax 字形表并增强单篇阅读页排版、公式引用与块锚点...");
  }
  const glyphCount = buildUnifiedMathJaxCss(postsDir, siteLibDir, extraMathJaxCss);
  if (!quiet) {
    console.log(`      已生成共享 MathJax 字形表 (${glyphCount} 条字形规则)`);
  }

  // Pass 1: Equation citation repair + ^blockId injection + build exact heading/block anchor index per page
  const rawHtmlMap = new Map();
  const anchorIndexes = new Map();
  for (const note of notes) {
    let content = fs.readFileSync(note.htmlFile, "utf8");
    content = content
      .replace(HEAD_INJECT_RE, "")
      .replace(NAV_INJECT_RE, "")
      .replace(MASTHEAD_INJECT_RE, "")
      .replace(PREVNEXT_INJECT_RE, "")
      .replace(COMMENTS_INJECT_RE, "")
      .replace(/(?: has-blog-masthead)+/g, "");
    const diagrams = note.rawBody.match(/^\s*(?:>\s*)*(?:`{3,}|~{3,})mermaid\b/gm)?.length || 0;
    const rendered = content.match(/<div\b[^>]*class="mermaid(?: [^"]*)?"[^>]*>\s*<svg\b/gi)?.length || 0;
    if (rendered < diagrams) throw Error(`Mermaid 导出不完整 ${note.key} (${rendered}/${diagrams})，请检查渲染和补丁`);
    if (/<mjx-c\b/i.test(content) && !glyphCount) throw Error("MathJax 字形缺失，请检查并更新补丁");
    content = repairEquationCitations(content, note.exportRel, note.diagnostics.brokenRefs);
    if (/class="em-math-citation-container"/.test(content)) throw Error("公式引用结构已变化，请更新补丁 " + note.key);
    content = injectBlockReferenceIds(content, note.rawBody, note.exportRel);
    rawHtmlMap.set(note.exportRel, content);
    anchorIndexes.set(note.exportRel, buildPageAnchorIndex(content));
  }

  const publicMeta = publicMetadata(exportMeta, notes, existingPostsFiles, config);
  fs.writeFileSync(metaPath, JSON.stringify(publicMeta), "utf8");

  if (notes.length) appliedPatches.push(...patchWebpageRuntimeScripts(siteLibDir, buildVer, exportMeta.pluginVersion));

  const posts = notes.map((n) => n.post);
  fs.writeFileSync(
    path.join(siteLibDir, "scripts", "posts-index.js"),
    `window.BLOG_POSTS_INDEX = ${JSON.stringify(posts).replaceAll("<", "\\u003c")};\n`,
    "utf8",
  );

  // Build per-topic ordered sequence so Prev/Next follows chapter progression within the same topic
  const prevNextBySlug = new Map();
  const postsByCategory = new Map();
  for (const p of posts) {
    if (!postsByCategory.has(p.category)) postsByCategory.set(p.category, []);
    postsByCategory.get(p.category).push(p);
  }
  for (const group of postsByCategory.values()) {
    const ordered = [...group].sort(compareTopicPosts);
    for (let i = 0; i < ordered.length; i++) {
      prevNextBySlug.set(ordered[i].slug, {
        prevPost: ordered[i - 1] || null,
        nextPost: ordered[i + 1] || null,
      });
    }
  }

  // Pass 2: Sanitize unpublished links, resolve cross-page heading anchors, and inject editorial chrome
  for (let idx = 0; idx < notes.length; idx++) {
    const note = notes[idx];
    const p = note.post;
    const { prevPost = null, nextPost = null } = prevNextBySlug.get(note.slug) || {};
    let content = rawHtmlMap.get(note.exportRel);

    content = sanitizeAndResolveHtmlLinks({
      htmlText: content,
      expRel: note.exportRel,
      rawBody: note.rawBody,
      publishedExportMap,
      existingPostsFiles,
      anchorIndexes,
      publicLabels: config.public_labels || {},
      diagnostics: note.diagnostics,
    });

    const authorSafe = esc(config.author || "Blog");
    const catEncoded = encodeURIComponent(p.category);
    const catSafe = esc(p.category);
    const titleSafe = esc(p.title);
    const dateSafe = esc(p.date);

    content = content.replace(
      /<title>[\s\S]*?<\/title>/i,
      `<title>${titleSafe} · ${authorSafe}</title>`,
    );
    content = content.replace(
      /<meta property="og:title" content="[^"]*">/i,
      `<meta property="og:title" content="${titleSafe}">`,
    );
    content = content.replace(
      /src="site-lib\/scripts\/webpage\.js(?:\?v=[^"]*)?"/,
      `src="site-lib/scripts/webpage.js?v=${buildVer}"`,
    );
    if (!content.includes('id="navbar"') || !content.includes("markdown-preview-sizer") ||
        !content.includes("site-lib/scripts/webpage.js")) {
      throw Error(`Webpage HTML Export ${exportMeta.pluginVersion} 页面结构已变化，请更新补丁 ${note.key}`);
    }
    content = content.replace(MJX_STYLE_RE, "")
      .replace(/\sfilesource=(?:"[^"]*"|'[^']*')/gi, "")
      .replace(/<meta (?:name="description"|property="og:description") content="[^"]*">/gi,
        (tag) => tag.replace(/content="[^"]*"/, () => `content="${esc(p.summary)}"`));

    const headSnippet = `<!-- BLOG-HEAD-START -->
<link rel="stylesheet" href="site-lib/styles/mathjax-complete.css?v=${buildVer}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Serif+SC:wght@400;600;700&display=swap" rel="stylesheet" media="print" onload="this.media='all'">
<link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/lxgw-wenkai-screen-webfont@1.7.0/style.css" media="print" onload="this.media='all'">
<link rel="stylesheet" href="site-lib/styles/blog-modern-override.css?v=${buildVer}">
<script src="../assets/posts.js?v=${buildVer}"></script>
<script type="module" src="../assets/search.js?v=${buildVer}"></script>
<script defer src="site-lib/scripts/blog-enhance.js?v=${buildVer}"></script>
<!-- BLOG-HEAD-END -->`;
    content = content.replace("</head>", `${headSnippet}\n</head>`);

    const navSnippet = `<!-- BLOG-NAV-START -->
<div class="blog-top-header">
  <div class="blog-breadcrumbs">
    <a class="bc-brand" href="../index.html">${authorSafe}<span class="bc-dot">.</span></a>
    <span class="bc-sep">/</span>
    <a href="../index.html?cat=${catEncoded}#archive">${catSafe}</a>
    <span class="bc-sep">/</span>
    <span class="bc-current">${titleSafe}</span>
  </div>
  <div class="blog-header-actions">
    <button class="blog-hdr-btn" id="blogNoteSearchBtn" title="搜索全站文章 (⌘K)">
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
      <span>搜索</span>
      <kbd style="font-family:monospace;font-size:11px;opacity:0.75">⌘K</kbd>
    </button>
    <a class="blog-hdr-icon" href="../rss.xml" target="_blank" title="RSS 订阅">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 11a9 9 0 0 1 9 9"/><path d="M4 4a16 16 0 0 1 16 16"/><circle cx="5" cy="19" r="1"/></svg>
    </a>
    <button class="blog-hdr-icon" id="blogNoteThemeBtn" title="切换亮/暗色主题">
      <svg id="noteIconSun" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="display:none"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>
      <svg id="noteIconMoon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="display:none"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
    </button>
  </div>
</div>
<!-- BLOG-NAV-END -->`;
    content = content.replace(/<div id="navbar">[\s\S]*?<\/div>/, `<div id="navbar">${navSnippet}</div>`);

    const tagsHtml = (p.tags || []).map((t) => `<span>#${esc(t)}</span>`).join("");
    const tagsWrap = tagsHtml ? `<div class="blog-article-tags">${tagsHtml}</div>` : "";
    const mastheadSnippet = `<!-- BLOG-MASTHEAD-START -->
<header class="blog-article-masthead">
  <div class="blog-article-meta">
    <span>${dateSafe}</span>
    <span>·</span>
    <a class="meta-cat" href="../index.html?cat=${catEncoded}#archive">${catSafe}</a>
    <span>·</span>
    <span>${esc(p.word_count.toLocaleString("en-US"))} 字</span>
    <span>·</span>
    <span>约 ${p.read_min} 分钟阅读</span>
  </div>
  <h1 class="blog-article-title">${titleSafe}</h1>
  ${tagsWrap}
</header>
<!-- BLOG-MASTHEAD-END -->`;
    content = content.replace(
      /(<div class="markdown-preview-sizer[^"]*)"\s*>/,
      (_, prefix) => `${prefix} has-blog-masthead">${mastheadSnippet}`,
    );

    if (prevPost || nextPost) {
      const prevHtml = prevPost
        ? `<a class="blog-pn-link prev" href="../${esc(prevPost.url)}"><span class="blog-pn-label">← 上一篇 · ${esc(prevPost.category)}</span><span class="blog-pn-title">${esc(prevPost.title)}</span></a>`
        : "<div></div>";
      const nextHtml = nextPost
        ? `<a class="blog-pn-link next" href="../${esc(nextPost.url)}"><span class="blog-pn-label">${esc(nextPost.category)} · 下一篇 →</span><span class="blog-pn-title">${esc(nextPost.title)}</span></a>`
        : "<div></div>";
      const pnSnippet = `<!-- BLOG-PREVNEXT-START -->
<nav class="blog-prev-next" aria-label="相邻文章">
  ${prevHtml}
  ${nextHtml}
</nav>
<!-- BLOG-PREVNEXT-END -->`;
      if (content.includes('<div class="footer">')) {
        content = content.replace('<div class="footer">', `${pnSnippet}<div class="footer">`);
      }
    }

    const g = config.giscus || {};
    const gEnabled = g.enabled !== false;
    const gReady = Boolean(gEnabled && g.repo && g.repo_id && g.category_id);
    if (gEnabled && note.comments !== false) {
      const innerCommentsHtml = gReady
        ? '<div id="giscus-slot"></div>'
        : '<div class="blog-comments-placeholder">' +
          "<strong>评论区已就绪（待绑定 GitHub Discussions 公开仓库）</strong><br>" +
          "在你的公开仓库（例如独立 Pages 站点仓库）开启 Discussions 并安装 " +
          '<a href="https://github.com/apps/giscus" target="_blank" rel="noopener">Giscus App</a> 后，运行一行命令即可自动写入仓库 ID 并激活评论：<br>' +
          "<code>npm --prefix .blog run setup-giscus -- --repo GreenHandHand/&lt;公开仓库名&gt;</code>" +
          "</div>";
      const commentsSnippet = `<!-- BLOG-COMMENTS-START -->
<section class="blog-comments-section" id="blog-comments"
  data-configured="${gReady ? "true" : "false"}"
  data-repo="${esc(g.repo || "")}"
  data-repo-id="${esc(g.repo_id || "")}"
  data-category="${esc(g.category || "Announcements")}"
  data-category-id="${esc(g.category_id || "")}"
  data-mapping="${esc(String(g.mapping || "specific"))}"
  data-term="${esc(note.term || p.title)}"
  data-strict="${esc(String(g.strict ?? "0"))}"
  data-reactions="${esc(String(g.reactions_enabled ?? "1"))}"
  data-input-pos="${esc(String(g.input_position || "top"))}"
  data-lang="${esc(String(g.lang || "zh-CN"))}"
  data-theme-light="${esc(String(g.theme_light || "catppuccin_latte"))}"
  data-theme-dark="${esc(String(g.theme_dark || "catppuccin_mocha"))}">
  <div class="blog-comments-header">
    <span class="blog-comments-title">评论</span>
  </div>
  ${innerCommentsHtml}
</section>
<!-- BLOG-COMMENTS-END -->`;
      if (content.includes('<div class="footer">')) {
        content = content.replace('<div class="footer">', `${commentsSnippet}<div class="footer">`);
      }
    }

    fs.writeFileSync(note.htmlFile, content, "utf8");
  }

  // Emit stable posts/<slug>.html permalink stubs + moved-file historical redirects
  const occupiedRelUnderDist = new Set(notes.map((n) => `posts/${n.exportRel.toLowerCase()}`));
  for (const note of notes) {
    const slugRel = `posts/${note.slug}.html`;
    if (publishedExportMap.has(`${note.slug}.html`) && note.exportRel.toLowerCase() !== `${note.slug}.html`) {
      throw Error("固定链接与其他文章的原生路径冲突 " + slugRel);
    }
    if (!occupiedRelUnderDist.has(slugRel)) {
      const stubFull = path.join(stagingDir, slugRel);
      fs.mkdirSync(path.dirname(stubFull), { recursive: true });
      fs.writeFileSync(
        stubFull,
        renderPermalinkRedirectStub(slugRel, note.post.url, note.post.title),
        "utf8",
      );
      occupiedRelUnderDist.add(slugRel);
    }
  }
  if (previousManifest?.notes) {
    const currentBySlug = new Map(notes.map((n) => [n.slug, n]));
    for (const prev of previousManifest.notes) {
      const cur = currentBySlug.get(prev.slug);
      if (!cur || !prev.exportUrl) continue;
      const oldRel = decodeURIComponent(prev.exportUrl).normalize("NFC");
      if (
        oldRel.startsWith("posts/") &&
        oldRel.endsWith(".html") &&
        !oldRel.startsWith("posts/site-lib/") &&
        !oldRel.includes("\\") && !oldRel.includes(":") &&
        oldRel.split("/").every((part) => part && !part.startsWith(".")) &&
        !occupiedRelUnderDist.has(oldRel.toLowerCase())
      ) {
        const stubFull = path.join(stagingDir, oldRel);
        fs.mkdirSync(path.dirname(stubFull), { recursive: true });
        fs.writeFileSync(
          stubFull,
          renderPermalinkRedirectStub(oldRel, cur.post.url, cur.post.title),
          "utf8",
        );
        occupiedRelUnderDist.add(oldRel.toLowerCase());
      }
    }
  }
}
