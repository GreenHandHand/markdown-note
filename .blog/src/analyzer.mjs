import path from "node:path";
import { createHash } from "node:crypto";

const normalizeKey = (s) => String(s ?? "").normalize("NFC").toLowerCase().replace(/\.md$/i, "");
const basenameNoExt = (s) => path.posix.basename(String(s ?? "")).replace(/\.md$/i, "");
const splitWikiParts = (content) => String(content ?? "").split(/\\?\|/);

const LATEX_SYMBOLS = [
  [/\\varOmega\b/g, "Ω"],
  [/\\Omega\b/g, "Ω"],
  [/\\omega\b/g, "ω"],
  [/\\lambda\b/g, "λ"],
  [/\\Lambda\b/g, "Λ"],
  [/\\alpha\b/g, "α"],
  [/\\beta\b/g, "β"],
  [/\\gamma\b/g, "γ"],
  [/\\Gamma\b/g, "Γ"],
  [/\\delta\b/g, "δ"],
  [/\\Delta\b/g, "Δ"],
  [/\\varepsilon\b/g, "ε"],
  [/\\epsilon\b/g, "ε"],
  [/\\theta\b/g, "θ"],
  [/\\Theta\b/g, "Θ"],
  [/\\sigma\b/g, "σ"],
  [/\\Sigma\b/g, "Σ"],
  [/\\mu\b/g, "μ"],
  [/\\pi\b/g, "π"],
  [/\\tau\b/g, "τ"],
  [/\\xi\b/g, "ξ"],
  [/\\eta\b/g, "η"],
  [/\\rho\b/g, "ρ"],
  [/\\varphi\b/g, "φ"],
  [/\\phi\b/g, "φ"],
  [/\\psi\b/g, "ψ"],
  [/\\(?:neq|ne)\b/g, " ≠ "],
  [/\\(?:leq|le|leqslant)\b/g, " ≤ "],
  [/\\(?:geq|ge|geqslant)\b/g, " ≥ "],
  [/\\approx\b/g, " ≈ "],
  [/\\equiv\b/g, " ≡ "],
  [/\\sim\b/g, " ~ "],
  [/\\notin\b/g, " ∉ "],
  [/\\in\b/g, " ∈ "],
  [/\\subseteq\b/g, " ⊆ "],
  [/\\subset\b/g, " ⊂ "],
  [/\\cup\b/g, " ∪ "],
  [/\\cap\b/g, " ∩ "],
  [/\\times\b/g, "×"],
  [/\\cdot\b/g, "·"],
  [/\\(?:cdots|dots|ldots)\b/g, "…"],
  [/\\(?:Leftrightarrow|iff)\b/g, " ⇔ "],
  [/\\Rightarrow\b/g, " ⇒ "],
  [/\\(?:rightarrow|to)\b/g, " → "],
  [/\\forall\b/g, "∀"],
  [/\\exists\b/g, "∃"],
  [/\\infty\b/g, "∞"],
  [/\\sum\b/g, "∑"],
  [/\\prod\b/g, "∏"],
  [/\\int\b/g, "∫"],
  [/\\pm\b/g, "±"],
  [/\\mathbb\{R\}/g, "ℝ"],
  [/\\mathbb\{N\}/g, "ℕ"],
  [/\\mathbb\{Z\}/g, "ℤ"],
  [/\\mathbb\{C\}/g, "ℂ"],
  [/\\mathbb\{E\}/g, "𝔼"],
];

export function prettifyInlineTex(expr) {
  let s = String(expr ?? "").trim();
  const ref = s.match(/^\\(?:eq)?ref\{(?:eq:)?([^}]+)\}$/);
  if (ref) return `(${ref[1]})`;
  for (const [pat, rep] of LATEX_SYMBOLS) s = s.replace(pat, rep);
  s = s
    .replace(/\\(?:text|mathrm|mathbf|mathcal|operatorname|boldsymbol)\{([^{}]*)\}/g, "$1")
    .replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1/$2)")
    .replace(/\\sqrt\{([^{}]+)\}/g, "√($1)")
    .replace(/_\{([^{}]+)\}/g, "_$1")
    .replace(/\^\{([^{}]+)\}/g, "^$1")
    .replace(/\\[,;!:]/g, "")
    .replace(/\\(?:quad|qquad|left|right)\b/g, " ")
    .replace(/\\([{}|])/g, "$1")
    .replace(/\\[a-zA-Z]+/g, " ")
    .replace(/[{}]/g, "");
  return s.replace(/\s+/g, " ").trim();
}

export function stripFencedCodeBlocks(markdown) {
  const lines = String(markdown ?? "").split("\n");
  const out = [];
  let fence = null;
  for (const line of lines) {
    const stripped = line.replace(/^(?: {0,3}>[ \t]?)+/, "");
    if (fence) {
      if (fence.test(stripped)) fence = null;
      continue;
    }
    const open = stripped.match(/^ {0,3}(`{3,}|~{3,})/);
    if (open) {
      fence = new RegExp(`^ {0,3}${open[1][0]}{${open[1].length},}\\s*$`);
      continue;
    }
    out.push(line);
  }
  return out.join("\n");
}

function stripBalancedInlineFootnotes(line) {
  let out = "";
  let i = 0;
  while (i < line.length) {
    if (line.startsWith("^[", i)) {
      let depth = 1;
      let j = i + 2;
      while (j < line.length && depth > 0) {
        if (line[j] === "\\") {
          j += 2;
          continue;
        }
        if (line[j] === "[") depth++;
        else if (line[j] === "]") depth--;
        j++;
      }
      if (depth === 0) {
        i = j;
        continue;
      }
    }
    out += line[i++];
  }
  return out;
}

export function plainText(s, resolveWikiLabel = null) {
  return stripBalancedInlineFootnotes(String(s ?? ""))
    .replace(/!\[\[[^\]]*\]\]/g, "")
    .replace(/\[\[([^\]]+)\]\]/g, (_, v) => {
      const [target, ...opts] = splitWikiParts(v);
      const alias = opts.find((opt) => !/^(?:inline|center|inilne|\d+(?:x\d+)?)$/.test(opt.trim()));
      if (alias?.trim()) return alias.trim();
      const clean = target.trim();
      if (clean.startsWith("#")) return clean.slice(1);
      return resolveWikiLabel ? resolveWikiLabel(clean) : "相关笔记";
    })
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\$([^$\n]+)\$/g, (_, tex) => ` ${prettifyInlineTex(tex)} `)
    .replace(/\[\^[^\]]+\]/g, "")
    .replace(/(?:==|\*\*|[*_~`])+/g, "")
    .replace(/<\/?(?:br|sub|sup|u|mark|kbd|small|ins|del|span|font|div|p|em|strong|b|i|a)\b[^>]*>/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function extractCleanSummary(bodyWithoutFences, resolveWikiLabel, headings = [], maxLen = 220) {
  const cleaned = bodyWithoutFences.replace(
    /(?:\n[ \t>]*)*\$\$([\s\S]*?)\$\$(?:\n[ \t>]*)*/g,
    "\n",
  );
  const topParagraphs = [];
  const calloutParagraphs = [];

  for (const rawLine of cleaned.split("\n")) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    if (/^\[\^[\w\u3400-\u9fff-]+\]:/.test(trimmed)) continue;
    if (/^\^[\w\u3400-\u9fff-]+\s*$/.test(trimmed)) continue;
    const isQuoted = trimmed.startsWith(">");
    const unquoted = trimmed.replace(/^(?:>\s*)+/, "").trim();
    if (!unquoted) continue;
    if (
      unquoted.startsWith("#") ||
      unquoted.startsWith("|") ||
      /^\[![^\]]+\][+-]?/.test(unquoted) ||
      /^[-*_]{3,}\s*$/.test(unquoted)
    ) {
      continue;
    }
    if ((unquoted.startsWith("|") || unquoted.startsWith("<")) && unquoted.includes("[[") && unquoted.includes("|")) {
      continue;
    }
    const lineNoList = unquoted
      .replace(/^[-*+]\s+(?:\[[ xX]\]\s+)?/, "")
      .replace(/^\d+\.\s+/, "")
      .replace(/\s+\^[A-Za-z0-9_-]+\s*$/, "");
    const txt = plainText(lineNoList, resolveWikiLabel);
    if (!/[\p{L}\p{Script=Han}]/u.test(txt)) continue;
    if (txt.length < 16 && /[：:]$|可以得到$|可得$/.test(txt)) continue;
    if (!isQuoted) topParagraphs.push(txt);
    else calloutParagraphs.push(txt);
  }

  const chosen = topParagraphs.length ? topParagraphs : calloutParagraphs;
  const parts = [];
  let len = 0;
  for (const p of chosen) {
    parts.push(p);
    len += p.length;
    if (len >= maxLen * 1.15) break;
  }
  const joined = parts.join(" ").trim();
  if (!joined || joined.length < 10) {
    return headings.length ? `涵盖章节：${headings.slice(0, 5).join(" · ")}` : "";
  }
  if (joined.length > maxLen) {
    return joined.slice(0, maxLen).replace(/[ ，,、；;。]+$/, "") + "…";
  }
  return joined;
}

function findPublishedTarget(note, notes, rawName) {
  const name = rawName.trim().replace(/\.md$/i, "");
  if (!name) return note;
  const relative = path.posix.join(path.posix.dirname(note.key), name);
  const direct = notes.find((n) =>
    [normalizeKey(name), normalizeKey(relative)].includes(normalizeKey(n.key)),
  );
  if (direct) return direct;
  if (name.includes("/")) {
    const suffix = "/" + normalizeKey(name);
    const bySuffix = notes.filter((n) => normalizeKey(n.key).endsWith(suffix));
    return bySuffix.length === 1 ? bySuffix[0] : null;
  }
  const bySlugOrTitle = notes.filter((n) =>
    [basenameNoExt(n.key), n.post.title, n.slug].some(
      (candidate) => normalizeKey(candidate) === normalizeKey(basenameNoExt(name)),
    ),
  );
  return bySlugOrTitle.length === 1 ? bySlugOrTitle[0] : null;
}

const compactHeading = (s) =>
  String(s ?? "")
    .trim()
    .replace(/_\d+$/, "")
    .replace(/[\s_]+/g, "")
    .replace(/[?？!！:：,，.。()（）`*_~]/g, "")
    .toLowerCase();

/**
 * Fast, pure-Node static analysis of published notes for pre-publish `check` / `release`
 * and homepage/RSS index construction (zero external Markdown/KaTeX dependencies).
 */
export function analyzePublishedNotes(publishedRecords, config, assetResolver) {
  const publicLabels = config.public_labels || {};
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
    const resolveWiki = prelimResolveLabel(record.key);
    const noFence = stripFencedCodeBlocks(record.rawBody);
    const firstH1 = noFence.match(/^\s*#\s+([^\n]+)/);
    const h1Text = firstH1 ? plainText(firstH1[1], resolveWiki) : "";
    const title = String(fm.title || h1Text || basenameNoExt(record.key)).trim();
    const bodyForStats =
      firstH1 && h1Text === title ? noFence.slice(firstH1[0].length) : noFence;

    const tags = (Array.isArray(fm.tags) ? fm.tags : [fm.tags])
      .filter(Boolean)
      .map((t) => String(t).replace(/^#/, "").trim())
      .filter(Boolean);

    const parts = record.key.split("/");
    const folder = parts.length > 2 && /^\d+[_-]/.test(parts[0]) ? parts[1] : parts.at(-2);
    const category = String(
      fm.category || config.categories?.[record.key] || folder || tags[0] || "随笔",
    ).trim();
    const normOrderToken = (s) => String(s ?? "").normalize("NFKC").replace(/\s+/g, "").toLowerCase();
    const stem = basenameNoExt(record.key);
    const topicList = config.topic_order?.[category] || [];
    const topicIndex = topicList.findIndex((entry) => {
      const target = normOrderToken(entry);
      return (
        target === normOrderToken(title) ||
        target === normOrderToken(stem) ||
        target === normOrderToken(record.key)
      );
    });
    const featuredIdx = Object.keys(config.featured || {}).indexOf(title);
    const wc = bodyForStats.match(/[\p{Script=Han}]|[A-Za-z0-9_]+/gu)?.length || 0;

    const headings = [];
    const headingNorms = new Set();
    const blockIds = new Set();
    const eqTags = new Set();
    const fnDefs = new Set();
    const diagnostics = {
      brokenRefs: new Set(),
      formulaWarnings: new Set(),
      unselectedLinks: new Set(),
      hiddenLinks: new Set(),
    };

    for (const line of noFence.split("\n")) {
      const unquoted = line.replace(/^(?: {0,3}>[ \t]?)+/, "");
      const hm = unquoted.match(/^(#{1,6})\s+(.+)$/);
      if (hm) {
        const hTxt = plainText(hm[2], resolveWiki);
        if (hTxt) {
          if (hm[1].length >= 2) headings.push(hTxt);
          headingNorms.add(compactHeading(hTxt));
          const stripped = compactHeading(hTxt).replace(/算法$/, "");
          if (stripped) headingNorms.add(stripped);
        }
      }
      const bm = line.match(/(?:^|[ \t])\^([A-Za-z0-9_-]+)[ \t]*$/);
      if (bm) blockIds.add(`^${bm[1]}`);
      const fnDef = line.match(/^\[\^([\w\u3400-\u9fff-]+)\]:/);
      if (fnDef) {
        if (fnDefs.has(fnDef[1])) {
          diagnostics.brokenRefs.add(`重复脚注定义 · ${fnDef[1]}`);
        }
        fnDefs.add(fnDef[1]);
      }
    }

    for (const tm of noFence.matchAll(/\\tag\{([^{}]+)\}/g)) {
      const clean = tm[1].trim().replace(/[^A-Za-z0-9_.-]+/g, "-").replace(/^-+|-+$/g, "") || "0";
      eqTags.add(clean);
    }

    const explicitSummary = String(
      fm.summary || fm.description || config.summaries?.[title] || "",
    ).trim();
    const summary =
      explicitSummary || extractCleanSummary(bodyForStats, resolveWiki, headings, 220);

    return {
      key: record.key,
      slug: record.slug,
      rawBody: record.rawBody,
      sourceHash: record.contentHash,
      noFenceBody: noFence,
      meta: fm,
      publicLabels,
      headingNorms,
      blockIds,
      eqTags,
      fnDefs,
      outbound: new Set(),
      referencedAssets: new Map(),
      diagnostics,
      comments: fm.comments !== false,
      term: String(fm.comment_title || title),
      post: {
        slug: record.slug,
        title,
        date: record.date,
        category,
        summary,
        tags,
        series: String(fm.series || ""),
        order: Number.isFinite(fm.order) ? fm.order : topicIndex >= 0 ? topicIndex + 1 : null,
        word_count: wc,
        read_min: Math.max(1, Math.round(wc / 350)),
        pinned: fm.pinned ?? featuredIdx >= 0,
        pinned_rank: fm.pinned_rank ?? (featuredIdx < 0 ? 999 : featuredIdx),
        featured_summary: String(fm.featured_summary || config.featured?.[title] || ""),
        headings: headings.slice(0, 12),
        links: [],
        url: `posts/${record.slug}.html`,
        permalink: `posts/${record.slug}.html`,
      },
    };
  });

  // Pass 2: Validate cross-note links, anchors, footnotes, equation refs, and Git-tracked attachments
  for (const note of notes) {
    const src = note.noFenceBody.replace(/`[^`\n]+`/g, " ");

    const checkAsset = (rawTarget) => {
      const res = assetResolver.lookup(note.key, rawTarget);
      if (res.status === "ambiguous") {
        note.diagnostics.brokenRefs.add("同名附件，请指定路径 · " + res.paths.join(" / "));
      } else if (res.status === "untracked") {
        note.diagnostics.brokenRefs.add(`附件尚未加入 Git 跟踪 · ${res.path}`);
      } else if (res.status !== "ok") {
        note.diagnostics.brokenRefs.add(`缺失图片或手绘图 · ${basenameNoExt(rawTarget)}`);
      } else {
        note.referencedAssets.set(res.asset.trackedPath, res.asset.hash);
      }
    };

    const checkNoteLink = (cleanTarget, hasExplicitAlias, isMarkdownLink = false) => {
      let decoded = cleanTarget;
      try {
        decoded = decodeURIComponent(cleanTarget);
      } catch {}
      const [rawName, ...sections] = decoded.split("#");
      const name = rawName.trim();
      const anchor = sections.at(-1)?.trim();
      const target = findPublishedTarget(note, notes, name);
      if (!target) {
        if (isMarkdownLink && path.posix.extname(name) && !/\.md$/i.test(name)) return;
        note.diagnostics.unselectedLinks.add(`未收录双链 · ${basenameNoExt(name)}`);
        if (!hasExplicitAlias && !Object.hasOwn(publicLabels, cleanTarget)) {
          note.diagnostics.hiddenLinks.add(`未公开双链缺少别名 · ${cleanTarget}`);
        }
        return;
      }
      if (target !== note) note.outbound.add(target.post.slug);
      if (anchor) {
        const ok = anchor.startsWith("^")
          ? target.blockIds.has(anchor)
          : target.headingNorms.has(compactHeading(anchor)) ||
            target.headingNorms.has(compactHeading(anchor).replace(/算法$/, ""));
        if (!ok) {
          note.diagnostics.brokenRefs.add(`缺失章节锚点 · ${target.post.title}#${anchor}`);
        }
      }
    };

    // 1. Wikilinks and embeds: ![[...]] and [[...]]
    for (const m of src.matchAll(/(!?)\[\[([^\[\]\n]+)\]\]/g)) {
      const isEmbed = m[1] === "!";
      const [targetRaw, ...opts] = splitWikiParts(m[2]);
      const cleanTarget = targetRaw.trim();
      if (!cleanTarget) continue;
      const alias = opts.find((s) => !/^(?:inline|center|inilne|\d+(?:x\d+)?)$/.test(s.trim()));
      if (isEmbed) {
        if (/(?:\.excalidraw(?:\.md)?|\.(?:png|jpe?g|gif|svg|webp|avif))(?:#|$)/i.test(cleanTarget)) {
          checkAsset(cleanTarget);
        } else if (!cleanTarget.startsWith("#")) {
          // Embedded markdown note ![[note]]
          const target = findPublishedTarget(note, notes, cleanTarget.split("#")[0]);
          if (!target) {
            note.diagnostics.brokenRefs.add("未发布嵌入 · " + cleanTarget);
            note.diagnostics.unselectedLinks.add(`未收录双链 · ${basenameNoExt(cleanTarget.split("#")[0])}`);
          }
        }
      } else {
        checkNoteLink(cleanTarget, Boolean(alias?.trim()), false);
      }
    }

    // 2. Standard Markdown images & links: ![alt](url) and [label](url)
    for (const m of src.matchAll(/(!?)\[([^\]]*)\]\(([^)\n]+)\)/g)) {
      const isImg = m[1] === "!";
      const rawUrl = m[3].trim().split(/\s+/)[0];
      if (!rawUrl || /^(?:[a-z][\w+.-]*:|\/\/)/i.test(rawUrl)) continue;
      if (isImg) {
        let decoded = rawUrl;
        try {
          decoded = decodeURI(rawUrl);
        } catch {}
        checkAsset(decoded);
      } else {
        checkNoteLink(rawUrl, Boolean(m[2].trim()), true);
      }
    }

    // 3. Equation \ref{eq:N} / \eqref{eq:N}
    for (const rm of src.matchAll(/\\(?:eq)?ref\{(?:eq:)?([^{}]+)\}/g)) {
      const clean = rm[1].trim().replace(/[^A-Za-z0-9_.-]+/g, "-").replace(/^-+|-+$/g, "") || "0";
      if (!note.eqTags.has(clean)) {
        note.diagnostics.brokenRefs.add(`缺失公式编号 · mjx-eqn-${clean}`);
      }
    }

    // 4. Footnote references [^id] (excluding [^id]: definitions)
    for (const fm of src.matchAll(/\[\^([\w\u3400-\u9fff-]+)\](?!:)/g)) {
      if (!note.fnDefs.has(fm[1])) {
        note.diagnostics.brokenRefs.add(`缺失脚注定义 · ${fm[1]}`);
      }
    }

    note.post.links = [...note.outbound].sort();
    const assetSig = [...note.referencedAssets.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, h]) => `${k}:${h}`)
      .join("|");
    const sigPost = { ...note.post, url: note.post.permalink };
    note.signature = createHash("sha256")
      .update(JSON.stringify([sigPost, note.comments, note.term, note.rawBody, assetSig]))
      .digest("hex")
      .slice(0, 16);
  }

  return notes.sort(
    (a, b) =>
      b.post.date.localeCompare(a.post.date) || a.post.title.localeCompare(b.post.title, "zh-CN"),
  );
}
