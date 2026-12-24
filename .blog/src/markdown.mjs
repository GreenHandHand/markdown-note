import path from "node:path";
import { createHash } from "node:crypto";
import MarkdownIt from "markdown-it";
import { esc } from "../web/matching.js";
import { mathPlugin } from "./plugins/math.mjs";
import { calloutsPlugin, applyCalloutsToTokens } from "./plugins/callouts.mjs";
import {
  wikilinksPlugin,
  unpublishedHref,
  indexAnchorsAndBlocks,
  basenameNoExt,
  splitWikiParts,
} from "./plugins/wikilinks.mjs";

const normalizeKey = (s) => s.normalize("NFC").toLowerCase().replace(/\.md$/i, "");

export function plain(s, resolveWikiLabel = null) {
  return String(s ?? "")
    .replace(/!\[\[.*?\]\]/g, "")
    .replace(/\[\[([^\]]+)\]\]/g, (_, v) => {
      const [target, ...opts] = splitWikiParts(v);
      const alias = opts.find((opt) => !/^(?:inline|center|inilne|\d+(?:x\d+)?)$/.test(opt.trim()));
      if (alias?.trim()) return alias.trim();
      const clean = target.trim();
      if (clean.startsWith("#")) return clean.slice(1);
      return resolveWikiLabel ? resolveWikiLabel(clean) : "相关笔记";
    })
    .replace(/!?\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\$([^$\n]+)\$/g, "$1")
    .replace(/[*_~\x60]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function inlineTokensToPlain(children = [], note) {
  const parts = [];
  let asideDepth = 0;
  for (const child of children) {
    if (child.type === "aside_note_open") {
      asideDepth++;
      continue;
    }
    if (child.type === "aside_note_close") {
      asideDepth = Math.max(0, asideDepth - 1);
      continue;
    }
    if (
      asideDepth > 0 ||
      child.type === "image" ||
      child.type === "footnote_ref" ||
      child.type === "aside_note"
    ) {
      continue;
    }
    if (child.type === "wiki") {
      if (child.markup === "!") continue;
      const [target, ...opts] = splitWikiParts(child.content);
      const cleanTarget = target.trim();
      const alias = opts.find((s) => !/^(?:inline|center|inilne|\d+(?:x\d+)?)$/.test(s.trim()));
      if (!alias && !cleanTarget.startsWith("#") && !note.findTargetNote(cleanTarget)) {
        parts.push(Object.hasOwn(note.publicLabels, cleanTarget) ? note.publicLabels[cleanTarget] : "相关笔记");
      } else {
        parts.push(alias?.trim() || basenameNoExt(cleanTarget.split("#")[0]) || cleanTarget.replace(/^#/, ""));
      }
      continue;
    }
    if (child.type === "math_inline") {
      const ref = child.content.trim().match(/^\\(?:eq)?ref\{(?:eq:)?([^}]+)\}$/);
      if (ref) parts.push(`(${ref[1]})`);
      else parts.push(child.content.replace(/\\[a-zA-Z]+/g, "").replace(/[{}]/g, "").trim());
      continue;
    }
    if (child.type === "text" || child.type === "code_inline") {
      parts.push(child.content);
    } else if (child.type === "softbreak" || child.type === "hardbreak") {
      parts.push(" ");
    }
  }
  return parts.join("").replace(/\s+/g, " ").trim();
}

/**
 * Extract summary strictly from parsed paragraph inline tokens — NEVER from
 * fenced code blocks, indented code blocks, display math blocks, footnotes, or tables.
 */
function extractSummaryFromTokens(tokens, note) {
  let blockDepth = 0;
  let footnoteDepth = 0;
  let tableDepth = 0;
  const topParagraphs = [];
  const fallbackParagraphs = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.hidden) continue;
    if (t.type === "footnote_open") footnoteDepth++;
    else if (t.type === "footnote_close") footnoteDepth = Math.max(0, footnoteDepth - 1);
    else if (t.type === "table_open") tableDepth++;
    else if (t.type === "table_close") tableDepth = Math.max(0, tableDepth - 1);
    else if (
      t.type === "callout_open" ||
      t.type === "blockquote_open" ||
      t.type === "bullet_list_open" ||
      t.type === "ordered_list_open"
    ) {
      blockDepth++;
    } else if (
      t.type === "callout_close" ||
      t.type === "blockquote_close" ||
      t.type === "bullet_list_close" ||
      t.type === "ordered_list_close"
    ) {
      blockDepth = Math.max(0, blockDepth - 1);
    } else if (
      t.type === "paragraph_open" &&
      footnoteDepth === 0 &&
      tableDepth === 0 &&
      tokens[i + 1]?.type === "inline"
    ) {
      const txt = inlineTokensToPlain(tokens[i + 1].children, note);
      if (/[\p{L}\p{Script=Han}]/u.test(txt)) {
        if (blockDepth === 0) topParagraphs.push(txt);
        else fallbackParagraphs.push(txt);
      }
    }
  }
  const parts = [];
  for (const txt of topParagraphs.length ? topParagraphs : fallbackParagraphs) {
    if (txt.length < 16 && /[：:]$|可以得到$|可得$/.test(txt)) continue;
    parts.push(txt);
    if (parts.join(" ").length >= 32) break;
  }
  const result = parts.join(" ");
  return result.length < 14 ? "" : result.slice(0, 190);
}

export function createMarkdownEngine() {
  const md = new MarkdownIt({ html: false, linkify: false });
  mathPlugin(md);
  calloutsPlugin(md);
  wikilinksPlugin(md);
  return md;
}

function findPublishedTarget(note, notes, rawName) {
  const name = rawName.trim();
  if (!name) return note;
  const relative = path.posix.join(path.posix.dirname(note.key), name);
  const direct = notes.find((n) =>
    [normalizeKey(name), normalizeKey(relative)].includes(normalizeKey(n.key)),
  );
  if (direct) return direct;
  if (name.includes("/")) return null;
  const bySlugOrTitle = notes.filter((n) =>
    [basenameNoExt(n.key), n.post.title, n.slug].some(
      (candidate) => normalizeKey(candidate) === normalizeKey(basenameNoExt(name)),
    ),
  );
  return bySlugOrTitle.length === 1 ? bySlugOrTitle[0] : null;
}

function createLinkResolver(note, notes) {
  return (raw, isMarkdownLink = false) => {
    let value;
    try {
      value = decodeURIComponent(raw);
    } catch {
      return null;
    }
    if (!value.trim()) return null;
    const [rawName, ...sections] = value.split("#");
    const name = rawName.trim();
    const anchor = sections.at(-1)?.trim();
    const target = findPublishedTarget(note, notes, name);
    if (!target) {
      // Unknown file downloads are not unpublished articles.
      if (isMarkdownLink && path.posix.extname(name) && !/\.md$/i.test(name)) return null;
      note.diagnostics.unselectedLinks.add(`未收录双链 · ${basenameNoExt(name)}`);
      return unpublishedHref;
    }
    if (note !== target) note.outbound.add(target.post);
    const compact = (text) => text.replace(/[\s_]+/g, "").toLowerCase();
    const resolvedId =
      (anchor && target.anchors.get(anchor)) ||
      (anchor && target.toc.find((item) => compact(item.text) === compact(anchor))?.id) ||
      null;
    if (anchor && !resolvedId) {
      note.diagnostics.brokenRefs.add(`缺失章节锚点 · ${target.post.title}#${anchor}`);
      if (target === note) return null;
    }
    const baseHref = target === note && resolvedId ? "" : path.posix.basename(target.post.url);
    return baseHref + (resolvedId ? `#${encodeURIComponent(resolvedId)}` : "");
  };
}

export function renderNotes(publishedRecords, config, assetResolver) {
  const md = createMarkdownEngine();
  const publicLabels = config.public_labels || {};

  // Preliminary published name lookup so H1/heading bare wikilinks resolve public titles cleanly
  const prelimKeys = new Set(publishedRecords.map((r) => normalizeKey(r.key)));
  const prelimBasenames = new Map();
  for (const r of publishedRecords) {
    const base = normalizeKey(basenameNoExt(r.key));
    prelimBasenames.set(base, (prelimBasenames.get(base) || 0) + 1);
  }
  const prelimResolveLabel = (fromKey) => (cleanTarget) => {
    const name = cleanTarget.split("#")[0].trim();
    const rel = path.posix.join(path.posix.dirname(fromKey), name);
    if (
      prelimKeys.has(normalizeKey(name)) ||
      prelimKeys.has(normalizeKey(rel)) ||
      (!name.includes("/") && prelimBasenames.get(normalizeKey(basenameNoExt(name))) === 1)
    ) {
      return basenameNoExt(name);
    }
    return Object.hasOwn(publicLabels, cleanTarget) ? publicLabels[cleanTarget] : "相关笔记";
  };

  const notes = publishedRecords.map((record) => {
    const fm = record.meta;
    let body = record.rawBody;
    const resolveHeadingWiki = prelimResolveLabel(record.key);
    const heading = body.match(/^\s*#\s+([^\n]+)/);
    const headingText = heading?.[1].includes("[[")
      ? plain(heading[1], resolveHeadingWiki)
      : heading?.[1].trim();
    const title = String(fm.title || headingText || basenameNoExt(record.key)).trim();
    if (heading && headingText === title) {
      body = body.slice(heading[0].length);
    }
    const tags = (Array.isArray(fm.tags) ? fm.tags : [fm.tags])
      .filter(Boolean)
      .map((t) => String(t).replace(/^#/, ""));
    const rawClasses = fm.cssclasses ?? fm.cssclass ?? [];
    const cssClasses = (Array.isArray(rawClasses) ? rawClasses : String(rawClasses).split(/\s+/))
      .map((c) => String(c).trim())
      .filter((c) => /^[a-zA-Z0-9_-]+$/.test(c));
    const parts = record.key.split("/");
    const folder = parts.length > 2 && /^\d+_/.test(parts[0]) ? parts[1] : parts.at(-2);
    const category = String(
      fm.category || config.categories?.[record.key] || folder || tags[0] || "随笔",
    );
    const topicIndex = config.topic_order?.[category]?.indexOf(title) ?? -1;
    const featuredIdx = Object.keys(config.featured || {}).indexOf(title);
    const wc = body.match(/[\p{Script=Han}]|[\w]+/gu)?.length || 0;
    return {
      key: record.key,
      slug: record.slug,
      body,
      meta: fm,
      cssClasses,
      publicLabels,
      post: {
        slug: record.slug,
        title,
        date: record.date,
        category,
        summary: String(fm.summary || fm.description || config.summaries?.[title] || "").trim().slice(0, 190),
        tags,
        series: String(fm.series || ""),
        order: Number.isFinite(fm.order) ? fm.order : (topicIndex >= 0 ? topicIndex + 1 : null),
        word_count: wc,
        read_min: Math.max(1, Math.round(wc / 350)),
        pinned: fm.pinned ?? featuredIdx >= 0,
        pinned_rank: fm.pinned_rank ?? (featuredIdx < 0 ? 999 : featuredIdx),
        featured_summary: String(fm.featured_summary || config.featured?.[title] || ""),
        headings: [],
        links: [],
        url: `posts/${record.slug}.html`,
      },
      toc: [],
      outbound: new Set(),
      anchors: new Map(),
      referencedAssets: new Map(),
      diagnostics: {
        brokenRefs: new Set(),
        formulaWarnings: new Set(),
        unselectedLinks: new Set(),
        hiddenLinks: new Set(),
      },
      comments: fm.comments !== false,
      term: String(fm.comment_title || title),
    };
  });

  const renderHeadingPlain = (rawText, note) =>
    plain(rawText, (cleanTarget) => {
      const target = findPublishedTarget(note, notes, cleanTarget.split("#")[0]);
      if (target) return basenameNoExt(cleanTarget.split("#")[0]) || target.post.title;
      return Object.hasOwn(note.publicLabels, cleanTarget) ? note.publicLabels[cleanTarget] : "相关笔记";
    });

  // Pass 1: Tokenize, convert callouts and index headings/block IDs.
  for (const note of notes) {
    note.findTargetNote = (rawTarget) => findPublishedTarget(note, notes, rawTarget.split("#")[0]);
    note.tokens = md.parse(note.body, note);
    applyCalloutsToTokens(note.tokens, md, note);
    indexAnchorsAndBlocks(note.tokens, note, renderHeadingPlain, md);
  }

  // Pass 2: Resolve links strictly within published notes, resolve git-tracked assets, render HTML
  for (const note of notes) {
    note.resolveLink = createLinkResolver(note, notes);
    if (!note.post.summary) note.post.summary = extractSummaryFromTokens(note.tokens, note);
    note.renderImage = (target, label) => {
      const res = assetResolver.lookup(note.key, target);
      if (res.status === "ambiguous") {
        note.diagnostics.brokenRefs.add("同名附件，请指定路径 · " + res.paths.join(" / "));
        return esc(label);
      }
      if (res.status === "untracked") {
        note.diagnostics.brokenRefs.add(`附件尚未加入 Git 跟踪 · ${res.path}`);
        return esc(label);
      }
      if (res.status !== "ok") {
        note.diagnostics.brokenRefs.add(`缺失图片或手绘图 · ${basenameNoExt(target)}`);
        return esc(label);
      }
      note.referencedAssets.set(res.asset.trackedPath, res.asset.hash);
      return `<img loading="lazy" src="${esc(res.asset.readerUrl)}" alt="${esc(label)}">`;
    };
    for (const token of note.tokens) {
      let hideNextClose = false;
      for (const child of token.children || token.meta?.titleChildren || []) {
        if (child.type === "image") {
          let src = child.attrGet("src") || "";
          try {
            src = decodeURI(src);
          } catch {}
          if (/^(?:https?:|data:)/i.test(src)) continue;
          child.content = note.renderImage(src, child.content);
          child.type = "html_inline";
        } else if (child.type === "link_open") {
          const href = child.attrGet("href") || "";
          if (/^(?:https?:|mailto:)/i.test(href)) continue;
          const resolved = note.resolveLink(href, true);
          if (resolved) {
            child.attrSet("href", resolved);
            if (resolved === unpublishedHref) {
              child.attrSet("class", "unpublished");
              child.attrSet("title", "暂未发布");
            }
          } else {
            hideNextClose = true;
            child.hidden = true;
          }
        } else if (child.type === "link_close" && hideNextClose) {
          child.hidden = true;
          hideNextClose = false;
        }
      }
    }
    note.html = md.renderer.render(note.tokens, md.options, note);
    note.html = note.html.replace(
      /<a class="eq-ref" href="#eq-([^"]+)">\(([^<]*)\)<\/a>/g,
      (full, encodedId, labelHtml) => {
        const eqId = decodeURIComponent(encodedId);
        if (note.html.includes(`id="eq-${esc(eqId)}"`)) return full;
        note.diagnostics.brokenRefs.add(`缺失公式编号 · eq-${eqId}`);
        return `<span class="eq-ref-missing">(${labelHtml})</span>`;
      },
    );
    note.post.links = [...note.outbound].map((p) => p.slug).sort();
    const assetSig = [...note.referencedAssets.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, h]) => `${k}:${h}`)
      .join("|");
    note.signature = createHash("sha256")
      .update(
        JSON.stringify([
          note.post,
          note.comments,
          note.term,
          note.html,
          assetSig,
        ]),
      )
      .digest("hex")
      .slice(0, 16);
  }
  return notes.sort(
    (a, b) =>
      b.post.date.localeCompare(a.post.date) || a.post.title.localeCompare(b.post.title, "zh-CN"),
  );
}
