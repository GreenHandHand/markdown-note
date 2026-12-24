import { esc } from "../../web/matching.js";

const CALLOUT_ICONS = {
  note: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>',
  info: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>',
  abstract: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="8" height="4" x="8" y="2" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11h4"/><path d="M12 16h4"/><path d="M8 11h.01"/><path d="M8 16h.01"/></svg>',
  tip: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>',
  success: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>',
  question: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/></svg>',
  warning: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>',
  danger: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
  example: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="8" x2="21" y1="6" y2="6"/><line x1="8" x2="21" y1="12" y2="12"/><line x1="8" x2="21" y1="18" y2="18"/><line x1="3" x2="3.01" y1="6" y2="6"/><line x1="3" x2="3.01" y1="12" y2="12"/><line x1="3" x2="3.01" y1="18" y2="18"/></svg>',
  quote: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21c3 0 7-1 7-8V5c0-1.25-.756-2.017-2-2H4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2 1 0 1 0 1 1v1c0 1-1 2-2 2s-1 .008-1 1.031V20c0 1 0 1 1 1z"/><path d="M15 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2h-4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2h.75c0 2.25.25 4-2.75 4v3c0 1 0 1 1 1z"/></svg>',
  math: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h6"/><path d="M7 4v16"/><path d="M4 4h6"/><path d="m14 12 6 8"/><path d="m20 12-6 8"/></svg>',
  columns: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M12 3v18"/></svg>',
};

const FOLD_CHEVRON =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>';

const LAYOUT_METADATA = new Set(["kanban", "noicon", "transparent", "noindent", "noIndent"]);

function iconForType(type) {
  if (["info", "todo", "seealso", "more"].includes(type)) return CALLOUT_ICONS.info;
  if (["abstract", "summary", "tldr", "proof"].includes(type)) return CALLOUT_ICONS.abstract;
  if (["tip", "hint", "important"].includes(type)) return CALLOUT_ICONS.tip;
  if (["success", "check", "done"].includes(type)) return CALLOUT_ICONS.success;
  if (["question", "help", "faq"].includes(type)) return CALLOUT_ICONS.question;
  if (["warning", "caution", "attention"].includes(type)) return CALLOUT_ICONS.warning;
  if (["danger", "failure", "fail", "missing", "error", "bug"].includes(type)) return CALLOUT_ICONS.danger;
  if (["example"].includes(type)) return CALLOUT_ICONS.example;
  if (["quote", "cite"].includes(type)) return CALLOUT_ICONS.quote;
  if (["def", "thm", "theorem", "lemma", "proposition", "corollary"].includes(type)) return CALLOUT_ICONS.math;
  if (["col2", "col3", "flex", "kanban"].includes(type)) return CALLOUT_ICONS.columns;
  return CALLOUT_ICONS.note;
}

/**
 * Transforms Obsidian callout blockquotes (`> [!type|metadata]+/- Title`) into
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
      const [rawType, ...metaParts] = match[1].split("|").map((s) => s.trim());
      const calloutType = (rawType || "note").toLowerCase();
      const metadata = metaParts.join("|").trim();
      const isDefFrame = calloutType === "definition" || calloutType === "title";
      const explicitTitle = match[3].trim();
      const fallbackTitle = isDefFrame
        ? ""
        : metadata && !LAYOUT_METADATA.has(metadata)
          ? metadata
          : rawType || "Note";
      const titleText = explicitTitle || fallbackTitle;

      t.type = "callout_open";
      t.tag = "details";
      t.markup = match[2];
      t.meta = {
        calloutType,
        metadata,
        isDefFrame,
        titleChildren: titleText ? md.parseInline(titleText, note)[0]?.children || [] : [],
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
    const isCollapsible = tok.markup === "+" || tok.markup === "-";
    const openAttr = tok.markup === "-" ? "" : " open";
    const idAttr = tok.attrGet("id");
    const idHtml = idAttr ? ` id="${esc(idAttr)}"` : "";
    const type = tok.meta?.calloutType || "note";
    const metadata = tok.meta?.metadata || "";
    const metaAttr = metadata ? ` data-callout-metadata="${esc(metadata)}"` : "";
    const titleHtml = md.renderer.renderInline(tok.meta?.titleChildren || [], opts, note);

    if (tok.meta?.isDefFrame) {
      const defLabel = metadata || (type === "definition" ? "Definition" : "");
      const labelHtml = defLabel ? `<span class="callout-def-kind">${esc(defLabel)}</span>` : "";
      const innerHtml = titleHtml ? `<span class="callout-title-inner">${titleHtml}</span>` : "";
      const foldHtml = isCollapsible
        ? `<span class="callout-fold" title="展开 / 折叠">${FOLD_CHEVRON}</span>`
        : "";
      return (
        `<details class="callout" data-callout="${esc(type)}"${idHtml}${metaAttr}${openAttr}>` +
        `<summary class="callout-title">${labelHtml}${innerHtml}${foldHtml}</summary>` +
        `<div class="callout-body callout-content">`
      );
    }

    const noIcon = metadata.toLowerCase().includes("noicon");
    const iconHtml = noIcon ? "" : `<span class="callout-icon" aria-hidden="true">${iconForType(type)}</span>`;
    const foldHtml = isCollapsible
      ? `<span class="callout-fold" title="展开 / 折叠">${FOLD_CHEVRON}</span>`
      : "";
    return (
      `<details class="callout" data-callout="${esc(type)}"${idHtml}${metaAttr}${openAttr}>` +
      `<summary class="callout-title">${iconHtml}<span class="callout-title-inner">${titleHtml}</span>${foldHtml}</summary>` +
      `<div class="callout-body callout-content">`
    );
  };

  md.renderer.rules.callout_close = () => `</div></details>\n`;
}
