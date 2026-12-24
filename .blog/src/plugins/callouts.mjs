import { esc } from "../../web/matching.js";
/**
 * Transforms Obsidian callout blockquotes (`> [!type]+/- Title`) into
 * semantic `<details class="callout" data-callout="type">` elements via tokens.
 */
export function applyCalloutsToTokens(tokens, md, note) {
  const stack = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.type === "blockquote_open") {
      const first = tokens[i + 2];
      const match =
        tokens[i + 1]?.type === "paragraph_open" &&
        first?.type === "inline" &&
        first.content.match(/^\[!([^\]]+)\]([+-]?)[ \t]*([^\n]*)/);
      if (!match) {
        stack.push(false);
        continue;
      }
      stack.push(true);
      const rawSpec = match[1].trim();
      const [rawType, customLabel] = rawSpec.split("|").map((s) => s.trim());
      const calloutType = (rawType || "note").toLowerCase();
      const titleText = match[3].trim() || customLabel || rawType || "Note";
      t.type = "callout_open";
      t.tag = "details";
      t.markup = match[2];
      t.meta = {
        calloutType,
        titleChildren: md.parseInline(titleText, note)[0]?.children || [],
      };
      const remaining = first.content.slice(match[0].length).replace(/^\n+/, "");
      first.content = remaining;
      first.children = remaining ? md.parseInline(remaining, note)[0]?.children || [] : [];
      if (!remaining) {
        tokens[i + 1].hidden = true;
        tokens[i + 3].hidden = true;
      }
    } else if (t.type === "blockquote_close") {
      if (stack.pop()) {
        t.type = "callout_close";
        t.tag = "details";
      }
    }
  }
}
export function calloutsPlugin(md) {
  md.renderer.rules.callout_open = (tokens, i, opts, note) => {
    const tok = tokens[i];
    const openAttr = tok.markup === "-" ? "" : " open";
    const idAttr = tok.attrGet("id");
    const idHtml = idAttr ? ` id="${esc(idAttr)}"` : "";
    const type = esc(tok.meta?.calloutType || "note");
    const titleHtml = md.renderer.renderInline(tok.meta?.titleChildren || [], opts, note);
    return `<details class="callout" data-callout="${type}"${idHtml}${openAttr}><summary>${titleHtml}</summary><div class="callout-body">`;
  };
  md.renderer.rules.callout_close = () => `</div></details>\n`;
}
