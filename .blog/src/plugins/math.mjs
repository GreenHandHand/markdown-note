import katex from "katex";
import { esc } from "../../web/matching.js";
function renderKatexExpr(rawExpr, displayMode, note) {
  const trimmed = rawExpr.trim();
  const ref = trimmed.match(/^\\(?:eq)?ref\{(?:eq:)?([^}]+)\}$/);
  if (ref) {
    const id = ref[1].trim();
    return `<a class="eq-ref" href="#eq-${encodeURIComponent(id)}">(${esc(id)})</a>`;
  }
  const tags = [...trimmed.matchAll(/\\tag\*?\{([^}]+)\}/g)].map((m) => m[1].trim());
  // Match Obsidian's MathJax `tags: 'none'` semantics:
  // - In display mode, {align}/{gather}/{equation} never auto-number lines unless explicit \tag{...} is used.
  // - In inline mode ($...$), normalize {align*}/{gather*} to math-mode {aligned}/{gathered}.
  const expr = displayMode
    ? trimmed.replace(/\\(begin|end)\{(align|gather|equation|alignat)\}/g, "\\$1{$2*}")
    : trimmed
        .replace(/\\(begin|end)\{align\*?\}/g, "\\$1{aligned}")
        .replace(/\\(begin|end)\{gather\*?\}/g, "\\$1{gathered}");
  try {
    const html = katex.renderToString(expr, {
      displayMode,
      trust: false,
      strict: "ignore",
      maxSize: 50,
      output: "htmlAndMathml",
    });
    if (tags.length) {
      // All numbers in the same align environment jump to its shared KaTeX layout.
      const anchors = tags.slice(1).map(id => `<span id="eq-${esc(id)}"></span>`).join("");
      return `<div class="equation" id="eq-${esc(tags[0])}">${anchors}${html}</div>`;
    }
    return html;
  } catch (error) {
    note?.diagnostics?.formulaWarnings.add(`公式渲染异常 · ${error.message.slice(0, 90)}`);
    return `<code class="math-error">${esc(trimmed)}</code>`;
  }
}
function renderMixedTextAndMath(text, note) {
  const parts = [];
  let pos = 0;
  const re = /\$([^$\n]+)\$/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > pos) parts.push(esc(text.slice(pos, m.index)));
    parts.push(renderKatexExpr(m[1], false, note));
    pos = re.lastIndex;
  }
  if (pos < text.length) parts.push(esc(text.slice(pos)));
  return parts.join("");
}
function extractBraceArg(str) {
  let depth = 0;
  const start = str.indexOf("{");
  if (start < 0) return { arg: "", rest: str };
  for (let i = start; i < str.length; i++) {
    if (str[i] === "{" && str[i - 1] !== "\\") depth++;
    else if (str[i] === "}" && str[i - 1] !== "\\") {
      depth--;
      if (depth === 0) {
        return { arg: str.slice(start + 1, i), rest: str.slice(i + 1).trim() };
      }
    }
  }
  return { arg: str.slice(start + 1), rest: "" };
}
function renderPseudocode(source, note) {
  let caption = "";
  const rows = [];
  let indent = 0;
  let stepNo = 0;
  for (const rawLine of source.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (
      !line ||
      /^\\(?:begin|end)\{(?:algorithm|algorithmic)\}/.test(line)
    ) {
      continue;
    }
    if (line.startsWith("\\caption")) {
      caption = extractBraceArg(line.slice(8)).arg;
      continue;
    }
    // Inline comment extraction: \Comment{...}
    let commentHtml = "";
    let cleanLine = line;
    const cmIdx = cleanLine.indexOf("\\Comment{");
    if (cmIdx >= 0) {
      const { arg } = extractBraceArg(cleanLine.slice(cmIdx + 8));
      commentHtml = `<span class="alg-comment">▷ ${renderMixedTextAndMath(arg, note)}</span>`;
      cleanLine = cleanLine.slice(0, cmIdx).trim();
    }
    const pushRow = (html, depth, numbered = true) => {
      const num = numbered ? String(++stepNo) : "";
      rows.push(
        `<div class="alg-line" style="--alg-indent:${depth}">` +
          `<span class="alg-no tabular">${num}</span>` +
          `<span class="alg-body">${html}${commentHtml}</span>` +
          `</div>`,
      );
    };
    if (/^\\(?:Input|Require)\b/.test(cleanLine)) {
      const rest = cleanLine.replace(/^\\(?:Input|Require)\s*/, "");
      pushRow(`<strong>输入：</strong>${renderMixedTextAndMath(rest, note)}`, 0, false);
    } else if (/^\\(?:Output|Ensure)\b/.test(cleanLine)) {
      const rest = cleanLine.replace(/^\\(?:Output|Ensure)\s*/, "");
      pushRow(`<strong>输出：</strong>${renderMixedTextAndMath(rest, note)}`, 0, false);
    } else if (/^\\While\b/.test(cleanLine)) {
      const { arg } = extractBraceArg(cleanLine.slice(6));
      pushRow(`<span class="alg-kw">while</span> ${renderMixedTextAndMath(arg, note)} <span class="alg-kw">do</span>`, indent);
      indent++;
    } else if (/^\\(?:For|ForAll)\b/.test(cleanLine)) {
      const kwLen = cleanLine.startsWith("\\ForAll") ? 7 : 4;
      const { arg } = extractBraceArg(cleanLine.slice(kwLen));
      pushRow(`<span class="alg-kw">for</span> ${renderMixedTextAndMath(arg, note)} <span class="alg-kw">do</span>`, indent);
      indent++;
    } else if (/^\\If\b/.test(cleanLine)) {
      const { arg } = extractBraceArg(cleanLine.slice(3));
      pushRow(`<span class="alg-kw">if</span> ${renderMixedTextAndMath(arg, note)} <span class="alg-kw">then</span>`, indent);
      indent++;
    } else if (/^\\ElsIf\b/.test(cleanLine)) {
      indent = Math.max(0, indent - 1);
      const { arg } = extractBraceArg(cleanLine.slice(6));
      pushRow(`<span class="alg-kw">else if</span> ${renderMixedTextAndMath(arg, note)} <span class="alg-kw">then</span>`, indent);
      indent++;
    } else if (/^\\Else\b/.test(cleanLine)) {
      indent = Math.max(0, indent - 1);
      const rest = cleanLine.slice(5).trim();
      pushRow(`<span class="alg-kw">else</span>${rest ? " " + renderMixedTextAndMath(rest, note) : ""}`, indent);
      indent++;
    } else if (/^\\Repeat\b/.test(cleanLine)) {
      pushRow(`<span class="alg-kw">repeat</span>`, indent);
      indent++;
    } else if (/^\\Until\b/.test(cleanLine)) {
      indent = Math.max(0, indent - 1);
      const { arg } = extractBraceArg(cleanLine.slice(6));
      pushRow(`<span class="alg-kw">until</span> ${renderMixedTextAndMath(arg, note)}`, indent);
    } else if (/^\\(?:Function|Procedure)\b/.test(cleanLine)) {
      const first = extractBraceArg(cleanLine);
      const second = extractBraceArg(first.rest);
      const kw = cleanLine.startsWith("\\Function") ? "function" : "procedure";
      pushRow(
        `<span class="alg-kw">${kw}</span> <span class="alg-fn">${esc(first.arg)}</span>(${renderMixedTextAndMath(second.arg, note)})`,
        indent,
      );
      indent++;
    } else if (/^\\End(?:While|For|If|Function|Procedure)\b/.test(cleanLine)) {
      indent = Math.max(0, indent - 1);
      const endName = cleanLine.replace(/^\\End/, "").toLowerCase();
      pushRow(`<span class="alg-kw">end ${esc(endName)}</span>`, indent);
    } else if (/^\\Return\b/.test(cleanLine)) {
      const rest = cleanLine.replace(/^\\Return\s*/, "");
      pushRow(`<span class="alg-kw">return</span> ${renderMixedTextAndMath(rest, note)}`, indent);
    } else if (/^\\State\b/.test(cleanLine)) {
      const rest = cleanLine.replace(/^\\State\s*/, "");
      pushRow(renderMixedTextAndMath(rest, note), indent);
    } else {
      pushRow(renderMixedTextAndMath(cleanLine, note), indent);
    }
  }
  note.algorithmCount = (note.algorithmCount || 0) + 1;
  const headerHtml = caption
    ? `<figcaption class="alg-caption"><span class="alg-label">Algorithm ${note.algorithmCount}</span> ${renderMixedTextAndMath(caption, note)}</figcaption>`
    : "";
  return `<figure class="algorithm">${headerHtml}<div class="alg-lines">${rows.join("")}</div></figure>`;
}
function mathBlockRule(state, start, end, silent) {
  const line = (i) => state.src.slice(state.bMarks[i] + state.tShift[i], state.eMarks[i]).trim();
  const first = line(start);
  if (!first.startsWith("$$")) return false;
  // Single-line $$ ... $$ (possibly followed by ^blockId)
  const singleMatch = first.length > 3 && first.match(/^\$\$([\s\S]+?)\$\$(?:[ \t]+\^([\w\u3400-\u9fff-]+))?$/);
  if (singleMatch) {
    if (silent) return true;
    const token = state.push("math_block", "div", 0);
    token.content = singleMatch[1].trim();
    token.markup = "$$";
    token.block = true;
    if (singleMatch[2]) token.meta = { blockId: "^" + singleMatch[2] };
    state.line = start + 1;
    return true;
  }
  let last = start + 1;
  let trailingBlockId = null;
  while (last < end) {
    const cur = line(last);
    const closeMatch = cur.match(/^(.*)\$\$(?:[ \t]+\^([\w\u3400-\u9fff-]+))?$/);
    if (closeMatch) {
      trailingBlockId = closeMatch[2] ? "^" + closeMatch[2] : null;
      break;
    }
    last++;
  }
  if (last === end) return false;
  if (silent) return true;
  const rawBlock = state.getLines(start, last + 1, state.blkIndent, false).trim();
  const stripped = rawBlock
    .replace(/^\$\$/, "")
    .replace(/\$\$(?:[ \t]+\^[\w\u3400-\u9fff-]+)?$/, "")
    .trim();
  const token = state.push("math_block", "div", 0);
  token.content = stripped;
  token.markup = "$$";
  token.block = true;
  if (trailingBlockId) token.meta = { blockId: trailingBlockId };
  state.line = last + 1;
  return true;
}
export function matchInlineMath(text) {
  return text.match(/^(\$\$?)(?!\s)((?:\\.|[^$\\\n])+?)\1(?!\$)/);
}
export function mathPlugin(md) {
  md.block.ruler.before("fence", "math_block", mathBlockRule, {
    alt: ["paragraph", "blockquote", "list"],
  });
  md.renderer.rules.math_inline = (tokens, i, _opts, note) =>
    renderKatexExpr(tokens[i].content, tokens[i].markup === "$$", note);
  md.renderer.rules.math_block = (tokens, i, _opts, note) => {
    const tok = tokens[i];
    const html = renderKatexExpr(tok.content, true, note);
    const idAttr = tok.attrGet("id");
    if (idAttr) {
      return `<div class="math-anchor" id="${esc(idAttr)}">${html}</div>`;
    }
    return html;
  };
  const defaultFence =
    md.renderer.rules.fence ||
    ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options));
  md.renderer.rules.fence = (tokens, idx, options, env, self) => {
    const info = (tokens[idx].info || "").trim().split(/\s+/)[0].toLowerCase();
    if (info === "pseudo" || info === "pseudocode") {
      const id = tokens[idx].attrGet("id");
      const html = renderPseudocode(tokens[idx].content, env);
      return id ? `<div id="${esc(id)}">${html}</div>` : html;
    }
    return defaultFence(tokens, idx, options, env, self);
  };
}
