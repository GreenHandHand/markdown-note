import fs from "node:fs";
import path from "node:path";
import { esc } from "../web/matching.js";

const HEAD_INJECT_RE = /<!-- BLOG-HEAD-START -->[\s\S]*?<!-- BLOG-HEAD-END -->/g;
const NAV_INJECT_RE = /<!-- BLOG-NAV-START -->[\s\S]*?<!-- BLOG-NAV-END -->/g;
const MASTHEAD_INJECT_RE = /<!-- BLOG-MASTHEAD-START -->[\s\S]*?<!-- BLOG-MASTHEAD-END -->/g;
const PREVNEXT_INJECT_RE = /<!-- BLOG-PREVNEXT-START -->[\s\S]*?<!-- BLOG-PREVNEXT-END -->/g;
const COMMENTS_INJECT_RE = /<!-- BLOG-COMMENTS-START -->[\s\S]*?<!-- BLOG-COMMENTS-END -->/g;
const MJX_STYLE_RE = /<style id="MJX-CHTML-styles">([\s\S]*?)<\/style>/g;

const HTML_ENTITIES = {
  "&amp;": "&",
  "&lt;": "<",
  "&gt;": ">",
  "&quot;": '"',
  "&#39;": "'",
  "&#x27;": "'",
  "&nbsp;": " ",
};

function unescapeHtml(str) {
  return String(str ?? "").replace(
    /&(?:amp|lt|gt|quot|nbsp|#39|#x27|#(\d+)|#x([\da-fA-F]+));/g,
    (full, dec, hex) => {
      if (dec) return String.fromCodePoint(Number(dec));
      if (hex) return String.fromCodePoint(parseInt(hex, 16));
      return HTML_ENTITIES[full] ?? full;
    },
  );
}

function stripTags(htmlStr) {
  return unescapeHtml(String(htmlStr ?? "").replace(/<[^>]+>/g, "")).trim();
}

function encodePosixUrl(relPosix) {
  return relPosix
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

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
export function collectExplicitAliases(rawBody) {
  const aliases = new Set();
  if (!rawBody) return aliases;
  for (const m of rawBody.matchAll(/(?<!!)\[\[([^\[\]\n]+)\]\]/g)) {
    const parts = m[1].split(/\\?\|/);
    if (parts.length > 1) {
      const alias = parts
        .slice(1)
        .find((s) => !/^(?:inline|center|inilne|\d+(?:x\d+)?)$/.test(s.trim()));
      if (alias?.trim()) aliases.add(alias.trim());
    }
  }
  for (const m of rawBody.matchAll(/(?<!!)\[([^\]]+)\]\(([^)\n]+)\)/g)) {
    if (!/^(?:https?:|mailto:)/i.test(m[2].trim()) && m[1].trim()) {
      aliases.add(m[1].trim());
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
  const explicitAliases = collectExplicitAliases(rawBody);

  return htmlText.replace(/<a\b([^>]*)>([\s\S]*?)<\/a>/gi, (full, attrs, innerHtml) => {
    const hrefAttr = attrs.match(/\shref="([^"]*)"/i)?.[1];
    if (!hrefAttr) return full;
    const rawHref = unescapeHtml(hrefAttr).trim();
    if (!rawHref || /^(?:[a-z][\w+.-]*:|\/\/)/i.test(rawHref)) return full;

    // Leave header/footer/nav links to ../index.html, ../rss.xml, ../unpublished.html untouched
    if (rawHref.startsWith("../")) return full;

    // Same-page bare #hash (e.g. footnote #fn-1 or TOC)
    if (rawHref.startsWith("#")) {
      const decodedHash = decodeURIComponent(rawHref.slice(1));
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
    } else if (explicitAliases.has(visibleText)) {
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

function patchWebpageRuntimeScripts(siteLibDir, buildVer) {
  const webpageJsPath = path.join(siteLibDir, "scripts", "webpage.js");
  if (fs.existsSync(webpageJsPath)) {
    const orig = fs.readFileSync(webpageJsPath, "utf8");
    let patched = orig
      .replace(/\/metadata\.json(?:\?v=\d+)?/g, `/metadata.json?v=${buildVer}`)
      .replace(/\/graph-render-worker\.js(?:\?v=\d+)?/g, `/graph-render-worker.js?v=${buildVer}`)
      .replace(
        '(ObsidianSite.document?.pathname?.split("#")[0]?.split("?")[0]??"")+(t??"")',
        '(ObsidianSite.document?.pathname?.split("#")[0]?.split("?")[0]??"")',
      )
      .replace(
        ':t?.split("?")[0]?.split("#")[0]?.trim()??""',
        ':(()=>{const _p=t?.split("?")[0]?.split("#")[0]?.trim()??"";try{return decodeURIComponent(_p)}catch(_){return _p}})()',
      )
      .replace(
        'o&&(this.sizerEl.innerHTML=o.getHeaderWithContentRecursive().map((t=>t.outerHTML)).join(""))',
        'if(o){this.sizerEl.innerHTML=o.getHeaderWithContentRecursive().map((t=>t.outerHTML)).join("")}else{const _bh=decodeURIComponent(this.hash),_be=this.sizerEl.querySelector(\'[id="\'+_bh.replace(/"/g,"")+\'"]\');if(_be){const _cl=_be.cloneNode(!0);if(_cl.classList?.contains("callout")){_cl.classList.remove("is-collapsed");const _cc=_cl.querySelector(".callout-content");if(_cc)_cc.style.display=""}this.sizerEl.innerHTML=_cl.outerHTML}}',
      )
      .replace(
        'findByID(t){return t.startsWith("#")&&(t=t.substring(1)),this.find((e=>e.id===t))}',
        'findByID(t){let _r=t.startsWith("#")?t.substring(1):t;try{_r=decodeURIComponent(_r)}catch(_){}_r=_r.trim();const _ex=this.find((e=>e.id===_r||e._headerElement?.getAttribute("data-heading")===_r));if(_ex)return _ex;const _nm=s=>(s||"").trim().replace(/_\\d+$/,"").replace(/[\\s_]+/g,"_").replace(/[?？!！:：,，.。()（）]/g,"").toLowerCase(),_tg=_nm(_r);if(!_tg)return void 0;const _bn=this.find((e=>_nm(e.id)===_tg||_nm(e._headerElement?.getAttribute("data-heading"))===_tg||_nm(e._headerElement?.textContent)===_tg));if(_bn)return _bn;const _st=_tg.replace(/_?算法$/,"");return _st?this.find((e=>_nm(e._headerElement?.getAttribute("data-heading")).replace(/_?算法$/,"")===_st)):void 0}',
      )
      .replace(
        'scrollToHeader(t){console.log("Scrolling to header",t);const e=this.findHeader((e=>e.id==t));e&&e.scrollTo()}',
        'scrollToHeader(t){console.log("Scrolling to header",t);const e=this.headers.map((h=>h.findByID(t))).find(Boolean);if(e){e.scrollTo()}else{const _bh=decodeURIComponent(t),_el=this.documentEl?.querySelector(\'[id="\'+_bh.replace(/"/g,"")+\'"]\');if(_el){let _p=_el.closest(".callout");while(_p){_p.classList.remove("is-collapsed");const _cc=_p.querySelector(":scope > .callout-content");if(_cc)_cc.style.display="";_p=_p.parentElement?.closest(".callout")}_el.scrollIntoView({behavior:"smooth",block:"center"});_el.classList.remove("blog-target-flash");void _el.offsetWidth;_el.classList.add("blog-target-flash")}}}',
      )
      .replaceAll(
        "const e=this.findHeader((e=>e.id==t));",
        "const e=this.headers.map((h=>h.findByID(t))).find(Boolean);",
      )
      .replace(
        "free(){Module._free(e(this,mt)),Module._free(e(this,ft)),Module._free(e(this,bt)),Module._free(e(this,vt)),Module._FreeMemory()}",
        "free(){try{Module._free(e(this,mt)),Module._free(e(this,ft)),Module._free(e(this,bt)),Module._free(e(this,vt)),Module._FreeMemory()}catch(_){}}",
      );
    if (patched !== orig) fs.writeFileSync(webpageJsPath, patched, "utf8");
  }

  const workerJsPath = path.join(siteLibDir, "scripts", "graph-render-worker.js");
  if (fs.existsSync(workerJsPath)) {
    const orig = fs.readFileSync(workerJsPath, "utf8");
    const patched = orig
      .replace(
        'fontFamily:"Arial"',
        'fontFamily:\'-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif\'',
      )
      .replace("(t-4)/8-1/T/6*.9", "(t-3.1)/5.5-1/T/8*.7")
      .replace(
        "fill:invertColor(x.background,!0)",
        "fill:(x.text!=null?toHexString(x.text):invertColor(x.background,!0))",
      )
      .replace(
        "e.style.fill=invertColor(x.background,!0)",
        "e.style.fill=(x.text!=null?toHexString(x.text):invertColor(x.background,!0))",
      );
    if (patched !== orig) fs.writeFileSync(workerJsPath, patched, "utf8");
  }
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
  quiet = false,
}) {
  const postsDir = path.join(stagingDir, "posts");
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
  if (!fs.existsSync(customHeadInc)) fs.writeFileSync(customHeadInc, "", "utf8");

  const exportMeta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
  const sourceToExport = new Map();
  for (const [expKey, info] of Object.entries(exportMeta.webpages || {})) {
    if (info?.sourcePath) {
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

  // Remove any stale unexported .html files that are not in publishedExportSet
  const existingPostsFiles = new Set();
  for (const rel of fs.readdirSync(postsDir, { recursive: true })) {
    const posixRel = String(rel).replaceAll("\\", "/").normalize("NFC");
    const full = path.join(postsDir, rel);
    if (!fs.lstatSync(full).isFile()) continue;
    if (posixRel.endsWith(".html") && !posixRel.startsWith("site-lib/") && !publishedExportSet.has(posixRel)) {
      fs.unlinkSync(full);
      continue;
    }
    existingPostsFiles.add(posixRel);
  }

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
    content = repairEquationCitations(content, note.exportRel, note.diagnostics.brokenRefs);
    content = injectBlockReferenceIds(content, note.rawBody, note.exportRel);
    rawHtmlMap.set(note.exportRel, content);
    anchorIndexes.set(note.exportRel, buildPageAnchorIndex(content));
  }

  // Scrub metadata.json so zero unpublished notes or private descriptions leak
  const keepMetaPath = (p) => {
    const base = String(p ?? "").split("#")[0].normalize("NFC");
    return !base || publishedExportSet.has(base) || (!base.endsWith(".html") && existingPostsFiles.has(base));
  };
  const nextWebpages = {};
  for (const note of notes) {
    const w = exportMeta.webpages?.[note.exportRel];
    if (!w) continue;
    w.links = (w.links || []).filter(keepMetaPath);
    w.backlinks = (w.backlinks || []).filter(keepMetaPath);
    if (typeof w.description === "string" && w.description.includes("<a")) {
      w.description = sanitizeAndResolveHtmlLinks({
        htmlText: w.description,
        expRel: note.exportRel,
        rawBody: note.rawBody,
        publishedExportMap,
        existingPostsFiles,
        anchorIndexes,
        publicLabels: config.public_labels || {},
      });
    }
    nextWebpages[note.exportRel] = w;
  }
  exportMeta.webpages = nextWebpages;
  exportMeta.shownInTree = (exportMeta.shownInTree || []).filter(keepMetaPath);
  exportMeta.allFiles = (exportMeta.allFiles || []).filter(keepMetaPath);
  if (exportMeta.fileInfo) {
    for (const k of Object.keys(exportMeta.fileInfo)) {
      if (!keepMetaPath(k)) delete exportMeta.fileInfo[k];
    }
  }
  if (exportMeta.sourceToTarget) {
    for (const [src, target] of Object.entries(exportMeta.sourceToTarget)) {
      if (!keepMetaPath(target)) delete exportMeta.sourceToTarget[src];
    }
  }
  fs.writeFileSync(metaPath, JSON.stringify(exportMeta), "utf8");

  patchWebpageRuntimeScripts(siteLibDir, buildVer);

  const posts = notes.map((n) => n.post);
  fs.writeFileSync(
    path.join(siteLibDir, "scripts", "posts-index.js"),
    `window.BLOG_POSTS_INDEX = ${JSON.stringify(posts).replaceAll("<", "\\u003c")};\n`,
    "utf8",
  );

  // Pass 2: Sanitize unpublished links, resolve cross-page heading anchors, and inject editorial chrome
  for (let idx = 0; idx < notes.length; idx++) {
    const note = notes[idx];
    const p = note.post;
    const prevPost = posts[idx - 1] || null;
    const nextPost = posts[idx + 1] || null;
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
    content = content.replace(MJX_STYLE_RE, "");

    const headSnippet = `<!-- BLOG-HEAD-START -->
<link rel="stylesheet" href="site-lib/styles/mathjax-complete.css?v=${buildVer}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Serif+SC:wght@400;600;700&display=swap" rel="stylesheet">
<link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/lxgw-wenkai-screen-webfont@1.7.0/style.css">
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
    const gReady = Boolean(g.enabled && g.repo && g.repo_id && g.category_id);
    if (gReady && note.comments !== false) {
      const commentsSnippet = `<!-- BLOG-COMMENTS-START -->
<section class="blog-comments-section" id="blog-comments"
  data-configured="true"
  data-repo="${esc(g.repo)}"
  data-repo-id="${esc(g.repo_id)}"
  data-category="${esc(g.category || "Announcements")}"
  data-category-id="${esc(g.category_id)}"
  data-mapping="${esc(String(g.mapping || "specific"))}"
  data-term="${esc(note.term || p.title)}"
  data-strict="${esc(String(g.strict ?? "0"))}"
  data-reactions="${esc(String(g.reactions_enabled ?? "1"))}"
  data-input-pos="${esc(String(g.input_position || "top"))}"
  data-lang="${esc(String(g.lang || "zh-CN"))}"
  data-theme-light="${esc(String(g.theme_light || "noborder_light"))}"
  data-theme-dark="${esc(String(g.theme_dark || "noborder_dark"))}">
  <div class="blog-comments-header">
    <span class="blog-comments-title">评论</span>
  </div>
  <div id="giscus-slot"></div>
</section>
<!-- BLOG-COMMENTS-END -->`;
      if (content.includes('<div class="footer">')) {
        content = content.replace('<div class="footer">', `${commentsSnippet}<div class="footer">`);
      }
    }

    fs.writeFileSync(note.htmlFile, content, "utf8");
  }

  // Emit stable posts/<slug>.html permalink stubs + moved-file historical redirects
  const occupiedRelUnderDist = new Set(notes.map((n) => `posts/${n.exportRel}`));
  for (const note of notes) {
    const slugRel = `posts/${note.slug}.html`;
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
        !oldRel.includes("..") &&
        !occupiedRelUnderDist.has(oldRel)
      ) {
        const stubFull = path.join(stagingDir, oldRel);
        fs.mkdirSync(path.dirname(stubFull), { recursive: true });
        fs.writeFileSync(
          stubFull,
          renderPermalinkRedirectStub(oldRel, cur.post.url, cur.post.title),
          "utf8",
        );
        occupiedRelUnderDist.add(oldRel);
      }
    }
  }
}
