import path from "node:path";
import { esc } from "../../web/matching.js";
import { matchInlineMath } from "./math.mjs";
export const basenameNoExt = (s) => path.posix.basename(s).replace(/\.md$/i, "");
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
function makeInlineObsidianRule(plain) {
  return function obsidianInlineRule(state, silent) {
    const from = state.pos;
    const text = state.src.slice(from, state.posMax);
    // 1. Inline footnote ^[note]
    const inlineFoot = text.match(/^\^\[([^\]\n]+)\]/);
    if (inlineFoot) {
      if (!silent) {
        const token = state.push("aside_note", "span", 0);
        token.content = plain(inlineFoot[1]);
      }
      state.pos += inlineFoot[0].length;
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
  };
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
export function indexAnchorsAndBlocks(tokens, note, plain) {
  const stack = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.nesting === 1) stack.push(t);
    if (t.nesting === -1) stack.pop();
    if (t.type === "footnote_open" && t.meta?.id) {
      const fnAnchor = `^fn-${t.meta.id}`;
      note.anchors.set(fnAnchor, fnAnchor);
    }
    if (t.type === "math_block" && t.meta?.blockId) {
      note.anchors.set(t.meta.blockId, t.meta.blockId);
      t.attrSet("id", t.meta.blockId);
    }
    if (t.type === "heading_open") {
      const text = plain(tokens[i + 1]?.content || "");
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
        note.anchors.set(blockId, blockId);
        const paragraph = tokens[i - 1];
        const enclosing = stack.findLast(x => x.type === "callout_open" || x.type === "blockquote_open");
        const owner = (t.content.includes("\n") && enclosing) ||
          (paragraph.hidden && stack.findLast(x => x.type === "list_item_open")) || paragraph;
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
export function wikilinksPlugin(md, { plain }) {
  md.block.ruler.before("reference", "footnote_def", footnoteDefRule, {
    alt: ["paragraph", "reference"],
  });
  md.inline.ruler.before("link", "obsidian_inline", makeInlineObsidianRule(plain));
  md.renderer.rules.aside_note = (tokens, i) =>
    `<span class="aside-note">（${esc(tokens[i].content)}）</span>`;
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
    return `<aside class="footnote-item" id="^fn-${esc(id)}"><span class="footnote-label">注 ${esc(id)}</span><div class="footnote-body">`;
  };
  md.renderer.rules.footnote_close = () => `</div></aside>\n`;
  md.renderer.rules.wiki = (tokens, i, _opts, note) => {
    const [target, ...options] = tokens[i].content.split("|");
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
    if (href) return `<a href="${esc(href)}">${esc(label)}</a>`;
    if (alias?.trim() || cleanTarget.startsWith("#")) return esc(label);
    if (Object.hasOwn(note.publicLabels, cleanTarget)) return esc(note.publicLabels[cleanTarget]);
    note.diagnostics.hiddenLinks.add("未公开双链缺少别名 · " + cleanTarget);
    return "相关笔记（未公开）";
  };
}
