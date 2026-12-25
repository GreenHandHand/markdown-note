import fs from "node:fs";
import path from "node:path";
import { esc } from "../web/matching.js";

import { unescapeHtml } from "../src/entities.mjs";

export const MJX_STYLE_RE = /<style id="MJX-CHTML-styles">([\s\S]*?)<\/style>/g;

export function splitTopLevelCssRules(cssText) {
  const rules = [];
  let buf = "";
  let depth = 0;
  for (let i = 0; i < cssText.length; i++) {
    const ch = cssText[i];
    buf += ch;
    if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth <= 0) {
        depth = 0;
        const rule = buf.trim();
        if (rule) rules.push(rule);
        buf = "";
      }
    }
  }
  return rules;
}

export function buildUnifiedMathJaxCss(postsDir, siteLibDir, extraCss = "") {
  const stylesDir = path.join(siteLibDir, "styles");
  fs.mkdirSync(stylesDir, { recursive: true });
  const outCssPath = path.join(stylesDir, "mathjax-complete.css");
  const seen = new Set();
  const orderedRules = [];

  const absorb = (cssStr) => {
    for (let rule of splitTopLevelCssRules(cssStr)) {
      if (rule.startsWith("@font-face") && (rule.includes("/lib/mathjax/") || rule.includes("app://"))) {
        continue;
      }
      rule = rule
        .replaceAll('url("site-lib/fonts/', 'url("../fonts/')
        .replaceAll("url('site-lib/fonts/", "url('../fonts/");
      if (!seen.has(rule)) {
        seen.add(rule);
        orderedRules.push(rule);
      }
    }
  };

  if (fs.existsSync(outCssPath)) {
    absorb(fs.readFileSync(outCssPath, "utf8"));
  }
  for (const rel of fs.readdirSync(postsDir, { recursive: true }).sort()) {
    const posixRel = String(rel).replaceAll("\\", "/");
    if (!posixRel.endsWith(".html") || posixRel.startsWith("site-lib/")) continue;
    const txt = fs.readFileSync(path.join(postsDir, rel), "utf8");
    for (const m of txt.matchAll(MJX_STYLE_RE)) absorb(m[1]);
  }
  if (extraCss) absorb(extraCss);

  fs.writeFileSync(outCssPath, orderedRules.join("\n") + "\n", "utf8");
  return orderedRules.filter((r) => r.startsWith("mjx-c.mjx-c")).length;
}

function slugifyEqNum(numStr) {
  const clean = String(numStr ?? "")
    .trim()
    .replace(/[^A-Za-z0-9_.-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return `mjx-eqn-${clean || "0"}`;
}

export function repairEquationCitations(htmlText, expRel, brokenRefs = null) {
  const definedEqIds = new Set();
  htmlText = htmlText.replace(
    /(<div class="math math-block[^"]*">)([\s\S]*?<\/div>)/g,
    (full, openDiv, bodyChunk) => {
      const tagMatch = bodyChunk.match(/\\tag\{([^{}]+)\}/);
      if (!tagMatch) return full;
      const rawLabel = unescapeHtml(tagMatch[1]).trim();
      const eqId = slugifyEqNum(rawLabel);
      definedEqIds.add(eqId);
      if (openDiv.includes(' id="')) return full;
      return `${openDiv.slice(0, -1)} id="${esc(eqId)}" data-eq-label="${esc(rawLabel)}">${bodyChunk}`;
    },
  );

  for (const m of htmlText.matchAll(/\sid="(mjx-eqn-[^"]+)"/g)) {
    definedEqIds.add(unescapeHtml(m[1]));
  }

  if (!htmlText.includes("em-math-citation-container")) return htmlText;

  // Stitch paragraphs broken by block-level <div class="em-math-citation-container">
  const brokenPat =
    /(?:<span>\s*<\/span>)?((?:<\/(?:strong|em|b|i)>)*)<\/p>(?=\s*<div class="em-math-citation-container">)/g;
  let pos = 0;
  const outParts = [];
  for (const bm of htmlText.matchAll(brokenPat)) {
    if (bm.index < pos) continue;
    outParts.push(htmlText.slice(pos, bm.index));
    outParts.push(bm[1]);
    const afterStart = bm.index + bm[0].length;
    const emptyPIdx = htmlText.indexOf("<p></p>", afterStart);
    if (emptyPIdx !== -1) {
      const segment = htmlText
        .slice(afterStart, emptyPIdx)
        .replace(/<span>\s*<\/span>(?=\s*<div class="em-math-citation-container">)/g, "");
      outParts.push(segment, "</p>");
      pos = emptyPIdx + "<p></p>".length;
    } else {
      pos = afterStart;
    }
  }
  outParts.push(htmlText.slice(pos));
  htmlText = outParts.join("");

  htmlText = htmlText.replace(
    /(?:<span>\s*)?<div class="em-math-citation-container">\s*((?:<(?:strong|em|b|i)>)*)\s*<span class="em-math-citation">\(([^)]+)\)<\/span>\s*((?:<\/(?:strong|em|b|i)>)*)\s*<\/div>(?:\s*<\/span>)?/g,
    (_, preTags = "", numTxt = "", postTags = "") => {
      const cleanNum = unescapeHtml(numTxt).trim();
      const eqId = slugifyEqNum(cleanNum);
      if (!definedEqIds.has(eqId)) {
        if (brokenRefs) brokenRefs.add(`缺失公式编号 · ${eqId}`);
        return `${preTags}<span class="eq-ref-missing">(${esc(cleanNum)})</span>${postTags}`;
      }
      const href = `${expRel}#${eqId}`;
      return `${preTags}<a class="blog-eq-ref" href="${esc(href)}" data-eq-target="${esc(eqId)}">(${esc(cleanNum)})</a>${postTags}`;
    },
  );
  return htmlText;
}

function extractSearchTokensFromMd(mdChunk) {
  const s = mdChunk
    .replace(/\[![^\]]+\][+-]?/g, " ")
    .replace(/\$\$[\s\S]*?\$\$/g, " ")
    .replace(/\$[^$]+\$/g, " ")
    .replace(/\[\[([^\]|]+\|)?([^\]]+)\]\]/g, " $2 ")
    .replace(/\^\[[^\]]*\]/g, " ")
    .replace(/[*`_~>#\-\d.\s:|]+/g, " ");
  return (s.match(/[\u4e00-\u9fffA-Za-z]{2,}/g) || []).filter((t) => t.length >= 2);
}

export function injectBlockReferenceIds(htmlText, rawBody, expRel) {
  htmlText = htmlText.replace(/\s+id="\^[A-Za-z0-9_-]+"/g, "");
  htmlText = htmlText.replace(/<a\b[^>]*class="[^"]*internal-link[^"]*"[^>]*>/gi, (tag) =>
    tag.replace(/\shref="(#[^"]*)"/i, (_, hashPart) => ` href="${esc(expRel)}${hashPart}"`),
  );
  if (!rawBody) return htmlText;

  const lines = rawBody.split("\n");
  let inCode = false;
  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx];
    if (/^ {0,3}(?:`{3,}|~{3,})/.test(line.replace(/^(?: {0,3}>[ \t]?)+/, ""))) {
      inCode = !inCode;
      continue;
    }
    if (inCode) continue;
    const m = line.match(/(?:^|[ \t])\^([A-Za-z0-9_-]+)[ \t]*$/);
    if (!m) continue;
    const targetId = `^${m[1]}`;
    if (htmlText.includes(`id="${targetId}"`)) continue;

    const prefix = line.slice(0, m.index).replace(/^(?: {0,3}>[ \t]?)+/, "").trim();
    let blockLines;
    const isLineInCallout = /^\s*>/.test(line);
    if (prefix && !isLineInCallout) {
      blockLines = [prefix];
    } else if (prefix && isLineInCallout && /^[-*+\d]/.test(prefix)) {
      blockLines = [prefix];
    } else {
      let j = prefix ? idx : idx - 1;
      while (j >= 0 && !lines[j].trim()) j--;
      if (j < 0) continue;
      if (lines[j].trimStart().startsWith(">")) {
        let k = j;
        while (k >= 0 && lines[k].trim()) k--;
        blockLines = lines.slice(k + 1, j + 1);
      } else if (lines[j].trim().endsWith("$$")) {
        let k = j;
        if (lines[j].trim() === "$$") {
          k = j - 1;
          while (k >= 0 && !lines[k].trim().startsWith("$$")) k--;
        }
        blockLines = lines.slice(Math.max(0, k), j + 1);
      } else {
        blockLines = [lines[j]];
      }
    }

    const chunk = blockLines.join("\n").replace(/(?:^|[ \t])\^[A-Za-z0-9_-]+[ \t]*$/gm, "");
    const toks = extractSearchTokensFromMd(chunk);
    const texSnippets = [
      ...chunk
        .replace(/^\s*>\s*/gm, "")
        .matchAll(/\$\$([\s\S]*?)\$\$/g),
    ]
      .map((x) => x[1].trim())
      .filter(Boolean);
    const calloutMeta = chunk.match(/\[![^\]|]+\|([^\]]+)\]/);
    if (calloutMeta) toks.unshift(calloutMeta[1].trim());

    let anchorPos = -1;
    const isCallout =
      blockLines[0].trimStart().startsWith(">") && !(prefix && isLineInCallout && /^[-*+\d]/.test(prefix));
    const isMathOnly = !isCallout && chunk.trim().endsWith("$$");

    if (isCallout) {
      const searchKeys = [...toks.slice(-4)].reverse();
      for (const tk of searchKeys) {
        let pPos = htmlText.indexOf(tk);
        while (pPos !== -1) {
          let cOpen = -1;
          for (const cm of htmlText.slice(0, pPos).matchAll(/<div class="callout(?=[\s"])/g)) {
            cOpen = cm.index;
          }
          if (cOpen !== -1) {
            const windowPlain = htmlText
              .slice(cOpen, Math.min(htmlText.length, pPos + 800))
              .replace(/<[^>]+>/g, " ");
            if (toks.slice(-Math.min(2, toks.length)).every((k) => windowPlain.includes(k))) {
              anchorPos = cOpen;
              break;
            }
          }
          pPos = htmlText.indexOf(tk, pPos + 1);
        }
        if (anchorPos !== -1) break;
      }
      if (anchorPos === -1 && texSnippets.length) {
        const snip = texSnippets.at(-1);
        let pPos = htmlText.indexOf(esc(snip.slice(0, 24)));
        if (pPos === -1) pPos = htmlText.indexOf(snip.slice(0, 18));
        if (pPos !== -1) {
          for (const cm of htmlText.slice(0, pPos).matchAll(/<div class="callout(?=[\s"])/g)) {
            anchorPos = cm.index;
          }
        }
      }
    } else if (isMathOnly && texSnippets.length) {
      const snip = texSnippets.at(-1).slice(0, 22);
      let pPos = htmlText.indexOf(esc(snip));
      if (pPos === -1) pPos = htmlText.indexOf(snip.slice(0, 14));
      if (pPos !== -1) anchorPos = htmlText.lastIndexOf('<div class="math math-block', pPos);
    } else {
      for (const tk of [...toks].reverse()) {
        let pPos = htmlText.indexOf(tk);
        while (pPos !== -1) {
          const liOpen = htmlText.lastIndexOf("<li", pPos);
          const pOpen = htmlText.lastIndexOf('<div class="el-p"', pPos);
          const validLi = liOpen !== -1 && pPos - liOpen <= 1800 ? liOpen : -1;
          const validP = pOpen !== -1 && pPos - pOpen <= 2200 ? pOpen : -1;
          const candOpen = Math.max(validLi, validP);
          if (candOpen !== -1) {
            const windowPlain = htmlText
              .slice(candOpen, Math.min(htmlText.length, candOpen + 3000))
              .replace(/<[^>]+>/g, " ");
            if (toks.slice(-Math.min(3, toks.length)).every((k) => windowPlain.includes(k))) {
              anchorPos = candOpen;
              break;
            }
          }
          pPos = htmlText.indexOf(tk, pPos + 1);
        }
        if (anchorPos !== -1) break;
      }
    }

    if (anchorPos !== -1) {
      const tagEnd = htmlText.indexOf(">", anchorPos);
      if (tagEnd !== -1 && !htmlText.slice(anchorPos, tagEnd).includes(' id="')) {
        htmlText = htmlText.slice(0, tagEnd) + ` id="${esc(targetId)}"` + htmlText.slice(tagEnd);
      }
    }
  }
  return htmlText;
}

