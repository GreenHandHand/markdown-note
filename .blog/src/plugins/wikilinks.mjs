import path from "node:path";
import { esc } from "../../web/matching.js";
import { matchInlineMath } from "./math.mjs";
// One shared page outside posts/ so no private target appears in a URL.
export const unpublishedHref = "../unpublished.html";
export const basenameNoExt = (s) => path.posix.basename(s).replace(/\.md$/i, "");
export const splitWikiParts = (content) => content.split(/\\?\|/);

function isTableDelimiterLine(line) {
  return /^ {0,3}\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*(?::?-{3,}:?[ \t]*)?$/.test(
    line.replace(/^(?: {0,3}>[ \t]?)+/, ""),
  );
}

function escapePipesInsideWikiAndMath(line) {
  let out = "";
  let i = 0;
  while (i < line.length) {
    if (line[i] === "\\") {
      out += line.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (line[i] === "`") {
      let ticks = 1;
      while (line[i + ticks] === "`") ticks++;
      const close = line.indexOf("`".repeat(ticks), i + ticks);
      if (close < 0) {
        out += line.slice(i);
        break;
      }
      out += line.slice(i, close + ticks);
      i = close + ticks;
      continue;
    }
    if (line.startsWith("[[", i) || (line[i] === "!" && line.startsWith("![[", i))) {
      const prefixLen = line[i] === "!" ? 3 : 2;
      const close = line.indexOf("]]", i + prefixLen);
      if (close >= 0) {
        const inner = line.slice(i + prefixLen, close).replace(/(?<!\\)\|/g, "\\|");
        out += line.slice(i, i + prefixLen) + inner + "]]";
        i = close + 2;
        continue;
      }
    }
    const math = matchInlineMath(line.slice(i));
    if (math) {
      const inner = math[2].replace(/(?<!\\)\|/g, "\\|");
      out += math[1] + inner + math[1];
      i += math[0].length;
      continue;
    }
    out += line[i++];
  }
  return out;
}

/**
 * Shield unescaped `|` inside `[[...]]` and `$...$` ONLY within GFM table blocks.
 * `markdown-it`'s table cell parser unescapes `\|` back to `|` before inline rules run.
 */
function tablePipeShieldRule(state) {
  if (!state.src.includes("|")) return;
  const lines = state.src.split("\n");
  const inFence = new Array(lines.length).fill(false);
  let fence = null;
  for (let i = 0; i < lines.length; i++) {
    const stripped = lines[i].replace(/^(?: {0,3}>[ \t]?)+/, "");
    if (fence) {
      inFence[i] = true;
      if (fence.test(stripped)) fence = null;
      continue;
    }
    const open = stripped.match(/^ {0,3}(`{3,}|~{3,})/);
    if (open) {
      inFence[i] = true;
      fence = new RegExp(`^ {0,3}${open[1][0]}{${open[1].length},}\\s*$`);
    }
  }
  const tableLine = new Array(lines.length).fill(false);
  for (let i = 0; i < lines.length; i++) {
    if (inFence[i] || !isTableDelimiterLine(lines[i])) continue;
    tableLine[i] = true;
    for (let up = i - 1; up >= 0 && !inFence[up] && lines[up].includes("|") && lines[up].trim(); up--) {
      tableLine[up] = true;
    }
    for (let dn = i + 1; dn < lines.length && !inFence[dn] && lines[dn].includes("|") && lines[dn].trim(); dn++) {
      tableLine[dn] = true;
    }
  }
  let changed = false;
  for (let i = 0; i < lines.length; i++) {
    if (!tableLine[i]) continue;
    const next = escapePipesInsideWikiAndMath(lines[i]);
    if (next !== lines[i]) {
      lines[i] = next;
      changed = true;
    }
  }
  if (changed) state.src = lines.join("\n");
}

function matchInlineFootnote(text) {
  if (!text.startsWith("^[")) return null;
  let depth = 1;
  let i = 2;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "\n") return null;
    if (ch === "\\") {
      i += 2;
      continue;
    }
    if (ch === "`") {
      let ticks = 1;
      while (text[i + ticks] === "`") ticks++;
      const close = text.indexOf("`".repeat(ticks), i + ticks);
      if (close < 0 || text.slice(i, close).includes("\n")) return null;
      i = close + ticks;
      continue;
    }
    if (ch === "[") depth++;
    else if (ch === "]") {
      depth--;
      if (depth === 0) return { length: i + 1 };
    }
    i++;
  }
  return null;
}

/**
 * Block rule for Obsidian footnote definitions (`[^id]: content` + indented lines).
 * Registered AFTER `fence` and `code` (before `reference`), so fenced or indented
 * code blocks containing `[^1]: example` are NEVER touched.
 */
function footnoteDefRule(state, startLine, endLine, silent) {
  if (state.sCount[startLine] - state.blkIndent >= 4) return false;
  const startPos = state.bMarks[startLine] + state.tShift[startLine];
  const firstLine = state.src.slice(startPos, state.eMarks[startLine]);
  const match = firstLine.match(/^\[\^([\w\u3400-\u9fff-]+)\]:[ \t]*(.*)$/);
  if (!match) return false;
  if (silent) return true;
  const id = match[1];
  const lines = [match[2]];
  let nextLine = startLine + 1;
  while (nextLine < endLine) {
    if (state.isEmpty(nextLine)) {
      const lookahead = nextLine + 1;
      if (
        lookahead < endLine &&
        !state.isEmpty(lookahead) &&
        state.sCount[lookahead] - state.blkIndent >= 2
      ) {
        lines.push("");
        nextLine++;
        continue;
      }
      break;
    }
    if (state.sCount[nextLine] - state.blkIndent >= 2) {
      const raw = state.src.slice(state.bMarks[nextLine], state.eMarks[nextLine]);
      lines.push(raw.replace(/^(?:\t| {2,4})/, ""));
      nextLine++;
    } else {
      break;
    }
  }
  const openTok = state.push("footnote_open", "aside", 1);
  openTok.meta = { id };
  const oldParent = state.parentType;
  state.parentType = "blockquote";
  const innerTokens = state.md.parse(lines.join("\n"), state.env);
  for (const tok of innerTokens) state.tokens.push(tok);
  state.parentType = oldParent;
  state.push("footnote_close", "aside", -1);
  state.line = nextLine;
  return true;
}

function obsidianInlineRule(state, silent) {
  const from = state.pos;
  const text = state.src.slice(from, state.posMax);
  // 1. Balanced inline footnote ^[note with [[links]] or $math$]
  const inlineFoot = matchInlineFootnote(text);
  if (inlineFoot) {
    if (!silent) {
      state.push("aside_note_open", "span", 1);
      const savedMax = state.posMax;
      state.pos = from + 2;
      state.posMax = from + inlineFoot.length - 1;
      state.md.inline.tokenize(state);
      state.posMax = savedMax;
      state.push("aside_note_close", "span", -1);
    }
    state.pos = from + inlineFoot.length;
    return true;
  }
  // 2. Footnote reference [^id]
  const footRef = text.match(/^\[\^([\w\u3400-\u9fff-]+)\]/);
  if (footRef) {
    if (!silent) {
      const token = state.push("footnote_ref", "sup", 0);
      token.content = footRef[1];
    }
    state.pos += footRef[0].length;
    return true;
  }
  // 3. Obsidian wikilink or embed ![[target|alias]] / [[target#sec|alias]]
  const wiki = text.match(/^(!?)\[\[([^\]\n]+)\]\]/);
  if (wiki) {
    if (!silent) {
      const token = state.push("wiki", "", 0);
      token.markup = wiki[1];
      token.content = wiki[2];
    }
    state.pos += wiki[0].length;
    return true;
  }
  // 4. Inline math $...$ or $$...$$
  const math = matchInlineMath(text);
  if (math) {
    if (!silent) {
      const token = state.push("math_inline", "", 0);
      token.markup = math[1];
      token.content = math[2];
    }
    state.pos += math[0].length;
    return true;
  }
  return false;
}

function findPrecedingBlockOpenIndex(tokens, beforeIndex) {
  const closeToOpen = {
    callout_close: "callout_open",
    blockquote_close: "blockquote_open",
    paragraph_close: "paragraph_open",
    bullet_list_close: "bullet_list_open",
    ordered_list_close: "ordered_list_open",
    table_close: "table_open",
    footnote_close: "footnote_open",
  };
  for (let j = beforeIndex - 1; j >= 0; j--) {
    const t = tokens[j];
    if (t.hidden) continue;
    if (t.type === "math_block" || t.type === "fence") return j;
    const wantedOpen = closeToOpen[t.type];
    if (wantedOpen) {
      let depth = 1;
      for (let k = j - 1; k >= 0; k--) {
        if (tokens[k].type === t.type) depth++;
        else if (tokens[k].type === wantedOpen) {
          depth--;
          if (depth === 0) return k;
        }
      }
    }
    break;
  }
  return -1;
}

export function indexAnchorsAndBlocks(tokens, note, renderHeadingPlain) {
  const stack = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.nesting === 1) stack.push(t);
    if (t.nesting === -1) stack.pop();
    if (t.type === "footnote_open" && t.meta?.id) {
      let fnAnchor = `^fn-${t.meta.id}`;
      if (note.anchors.has(fnAnchor)) {
        note.diagnostics.brokenRefs.add(`重复脚注定义 · ${t.meta.id}`);
        while (note.anchors.has(fnAnchor)) fnAnchor += "-2";
      }
      t.meta.anchorId = fnAnchor;
      note.anchors.set(fnAnchor, fnAnchor);
    }
    if (t.type === "math_block" && t.meta?.blockId) {
      note.anchors.set(t.meta.blockId, t.meta.blockId);
      t.attrSet("id", t.meta.blockId);
    }
    if (t.type === "heading_open") {
      const text = renderHeadingPlain(tokens[i + 1]?.content || "", note);
      let id = text.replace(/\s+/g, "-") || "section";
      while (note.anchors.has(id)) id += "-2";
      t.attrSet("id", id);
      note.anchors.set(id, id);
      if (!note.anchors.has(text)) note.anchors.set(text, id);
      note.toc.push({ text, id, level: t.tag });
      note.post.headings.push(text);
    }
    if (t.type === "inline" && tokens[i - 1]?.type === "paragraph_open") {
      const standalone = t.content.trim().match(/^\^([\w\u3400-\u9fff-]+)$/);
      if (standalone) {
        const blockId = "^" + standalone[1];
        note.anchors.set(blockId, blockId);
        const targetIdx = findPrecedingBlockOpenIndex(tokens, i - 1);
        if (targetIdx >= 0 && !tokens[targetIdx].attrGet("id")) {
          tokens[targetIdx].attrSet("id", blockId);
          tokens[i - 1].hidden = true;
          t.children = [];
          t.content = "";
          if (tokens[i + 1]?.type === "paragraph_close") tokens[i + 1].hidden = true;
        } else {
          tokens[i - 1].attrSet("id", blockId);
          t.children = [];
          t.content = "";
        }
        continue;
      }
      const trailing = t.content.match(/(?:^|\s)\^([\w\u3400-\u9fff-]+)\s*$/);
      if (trailing) {
        const blockId = "^" + trailing[1];
        const isOwnLine = /\n\^[\w\u3400-\u9fff-]+\s*$/.test(t.content);
        note.anchors.set(blockId, blockId);
        const paragraph = tokens[i - 1];
        const enclosing = stack.findLast((x) => x.type === "callout_open" || x.type === "blockquote_open");
        const owner =
          (isOwnLine && enclosing) ||
          (paragraph.hidden && stack.findLast((x) => x.type === "list_item_open")) ||
          paragraph;
        if (owner.attrGet("id")) {
          t.children.unshift(new t.constructor("block_anchor", "span", 0));
          t.children[0].attrSet("id", blockId);
        } else owner.attrSet("id", blockId);
        const tail = t.children?.at(-1);
        if (tail?.type === "text") {
          tail.content = tail.content.replace(new RegExp(`\\s*\\^${trailing[1]}\\s*$`), "");
        }
      }
    }
  }
}

export function wikilinksPlugin(md) {
  md.core.ruler.before("block", "table_pipe_shield", tablePipeShieldRule);
  md.block.ruler.before("reference", "footnote_def", footnoteDefRule, {
    alt: ["paragraph", "reference"],
  });
  md.inline.ruler.before("link", "obsidian_inline", obsidianInlineRule);
  md.renderer.rules.aside_note_open = () => `<span class="aside-note">（`;
  md.renderer.rules.aside_note_close = () => `）</span>`;
  md.renderer.rules.block_anchor = (tokens, i) => `<span id="${esc(tokens[i].attrGet("id"))}"></span>`;
  md.renderer.rules.footnote_ref = (tokens, i, _opts, note) => {
    const id = tokens[i].content;
    if (!note.anchors.has("^fn-" + id)) {
      note.diagnostics.brokenRefs.add("缺失脚注定义 · " + id);
      return "";
    }
    return `<sup class="fn-ref"><a href="#%5Efn-${encodeURIComponent(id)}">[${esc(id)}]</a></sup>`;
  };
  md.renderer.rules.footnote_open = (tokens, i) => {
    const id = tokens[i].meta.id;
    const anchorId = tokens[i].meta.anchorId || `^fn-${id}`;
    return `<aside class="footnote-item" id="${esc(anchorId)}"><span class="footnote-label">注 ${esc(id)}</span><div class="footnote-body">`;
  };
  md.renderer.rules.footnote_close = () => `</div></aside>\n`;
  md.renderer.rules.wiki = (tokens, i, _opts, note) => {
    const [target, ...options] = splitWikiParts(tokens[i].content);
    const alias = options.find((s) => !/^(?:inline|center|inilne|\d+(?:x\d+)?)$/.test(s.trim()));
    const cleanTarget = target.trim();
    const label =
      alias?.trim() || basenameNoExt(cleanTarget.split("#")[0]) || cleanTarget.replace(/^#/, "");
    if (
      tokens[i].markup === "!" &&
      /(?:\.excalidraw(?:\.md)?|\.(?:png|jpe?g|gif|svg|webp|avif))(?:#|$)/i.test(cleanTarget)
    ) {
      return note.renderImage(cleanTarget, label);
    }
    const href = note.resolveLink(cleanTarget);
    if (href && href !== unpublishedHref) return `<a href="${esc(href)}">${esc(label)}</a>`;
    if (cleanTarget.startsWith("#")) return esc(label);
    let publicLabel = alias?.trim();
    if (!publicLabel && Object.hasOwn(note.publicLabels, cleanTarget)) {
      publicLabel = note.publicLabels[cleanTarget];
    }
    if (!publicLabel) {
      note.diagnostics.hiddenLinks.add("未公开双链缺少别名 · " + cleanTarget);
      publicLabel = "相关笔记";
    }
    if (!href) return esc(publicLabel);
    return `<a href="${unpublishedHref}" class="unpublished" title="暂未发布">${esc(publicLabel)}</a>`;
  };
}
