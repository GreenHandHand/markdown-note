import { edits } from "../patches/runtime.mjs";
import fs from "node:fs";
import path from "node:path";
import { esc } from "../web/matching.js";

/**
 * Simulates Obsidian `Webpage HTML Export` output structure (`<base href="...">`,
 * `site-lib/metadata.json`, `MJX-CHTML-styles`, `equation-citator`, Callouts, and internal links)
 * for deterministic, fast offline tests.
 */
export function createMockObsidianExporter(extraWebpages = {}) {
  return async ({ targetPostsDir, notes }) => {
    const siteLib = path.join(targetPostsDir, "site-lib");
    fs.mkdirSync(path.join(siteLib, "scripts"), { recursive: true });
    fs.mkdirSync(path.join(siteLib, "styles"), { recursive: true });
    fs.mkdirSync(path.join(siteLib, "fonts"), { recursive: true });
    for (const file of ["webpage.js", "graph-render-worker.js"]) {
      const fragments = edits.filter((e) => e[1] === file).map((e) => e[2]);
      fs.writeFileSync(path.join(siteLib, "scripts", file),
        '/* /metadata.json /graph-render-worker.js ' + fragments.join("\n") + ' */');
    }

    const webpages = { ...extraWebpages };
    const slugifyExportPath = (key) =>
      key
        .replace(/\.md$/i, ".html")
        .split("/")
        .map((seg) => seg.toLowerCase().replace(/\s+/g, "-"))
        .join("/");

    const allKnownMap = new Map(
      notes.map((n) => [n.key.toLowerCase().replace(/\.md$/i, ""), slugifyExportPath(n.key)]),
    );
    for (const n of notes) {
      const base = path.posix.basename(n.key, ".md").toLowerCase();
      if (!allKnownMap.has(base)) allKnownMap.set(base, slugifyExportPath(n.key));
    }

    for (const note of notes) {
      const expRel = slugifyExportPath(note.key);
      const depth = expRel.split("/").length - 1;
      const baseHref = depth === 0 ? "." : Array(depth).fill("..").join("/");
      const fullHtmlPath = path.join(targetPostsDir, expRel);
      fs.mkdirSync(path.dirname(fullHtmlPath), { recursive: true });

      const links = [];
      let renderedBody = "";
      const lines = note.rawBody.split("\n");
      let i = 0;
      while (i < lines.length) {
        const line = lines[i];
        if (line.trim().startsWith("```")) {
          const lang = line.trim().slice(3).trim() || "text";
          const codeLines = [];
          i++;
          while (i < lines.length && !lines[i].trim().startsWith("```")) {
            codeLines.push(esc(lines[i]));
            i++;
          }
          i++;
          renderedBody += `<pre><code class="language-${esc(lang)}">${codeLines.join("\n")}</code></pre>`;
          continue;
        }
        if (line.trim().startsWith("$$")) {
          const mathLines = [line.trim().slice(2)];
          if (!line.trim().slice(2).endsWith("$$")) {
            i++;
            while (i < lines.length && !lines[i].trim().includes("$$")) {
              mathLines.push(lines[i]);
              i++;
            }
            if (i < lines.length) mathLines.push(lines[i].replace(/\$\$.*$/, ""));
          } else {
            mathLines[0] = mathLines[0].slice(0, -2);
          }
          i++;
          const latex = mathLines.join("\n").trim();
          renderedBody += `<div class="el-div"><div class="math math-block is-loaded"><mjx-container display="true"><mjx-math data-latex="${esc(latex)}">${esc(latex)}</mjx-math></mjx-container></div></div>`;
          continue;
        }
        if (line.trimStart().startsWith("> [!")) {
          const headerMatch = line.match(/\[!([^\]|]+)(?:\|([^\]]+))?\]([+-]?)\s*(.*)/);
          const cType = (headerMatch?.[1] || "note").toLowerCase();
          const cMeta = headerMatch?.[2] || "";
          const cFold = headerMatch?.[3] ? " is-collapsible" : "";
          const cTitle = headerMatch?.[4] || cType;
          const innerLines = [];
          i++;
          while (i < lines.length && lines[i].trimStart().startsWith(">")) {
            innerLines.push(lines[i].replace(/^\s*>\s?/, ""));
            i++;
          }
          const innerHtml = innerLines
            .map((l) =>
              l.startsWith("- ") ? `<ul><li>${esc(l.slice(2))}</li></ul>` : `<p>${esc(l)}</p>`,
            )
            .join("");
          renderedBody += `<div class="callout${cFold}" data-callout="${esc(cType)}" data-callout-metadata="${esc(cMeta)}"><div class="callout-title">${esc(cTitle)}</div><div class="callout-content">${innerHtml}</div></div>`;
          continue;
        }
        const hm = line.match(/^(#{1,4})\s+(.+)$/);
        if (hm) {
          const level = hm[1].length;
          const rawH = hm[2].trim();
          const plainH = rawH.replace(/\[\[([^\]|]+\|)?([^\]]+)\]\]/g, "$2");
          const hId = `${plainH.replace(/\s+/g, "_")}_0`;
          renderedBody += `<div class="el-h${level}"><h${level} data-heading="${esc(plainH)}" id="${esc(hId)}">${renderInlineMock(rawH, allKnownMap, links)}</h${level}></div>`;
          i++;
          continue;
        }
        if (line.trim() && !/^\^[A-Za-z0-9_-]+\s*$/.test(line.trim())) {
          let pHtml = `<p>${renderInlineMock(line, allKnownMap, links)}</p>`;
          // HTML5 parser turns `<p>A <div class="em-math-citation-container">...</div> B</p>`
          // into `<p>A <span> </span></p><div class="em-math-citation-container">...</div> B<p></p>`
          if (pHtml.includes('class="em-math-citation-container"')) {
            pHtml = pHtml.replace(
              /<div class="em-math-citation-container">/,
              '<span> </span></p><div class="em-math-citation-container">',
            ).replace(/<\/p>$/, "<p></p>");
          }
          renderedBody += `<div class="el-p">${pHtml}</div>`;
        }
        i++;
      }

      const pageHtml = `<!DOCTYPE html><html lang="zh-cn"><head>
<title>${esc(note.post.title)}</title>
<base href="${baseHref}">
<meta property="og:title" content="${esc(note.post.title)}">
<script async id="webpage-script" src="site-lib/scripts/webpage.js"></script>
<style id="MJX-CHTML-styles">@font-face { src: url("app://obsidian.md/lib/mathjax/chtml.woff"); } mjx-c.mjx-c1D44E::before { content: "a"; }</style>
</head><body class="publish theme-light"><div id="main"><div id="navbar"></div><div id="main-horizontal"><div id="center-content"><div class="obsidian-document"><div class="markdown-preview-sizer markdown-rendered">${renderedBody}<div class="footer"></div></div></div></div></div></div></body></html>`;
      fs.writeFileSync(fullHtmlPath, pageHtml, "utf8");

      webpages[expRel] = {
        title: note.post.title,
        description: renderedBody,
        links,
        backlinks: [],
        sourcePath: note.key,
        exportPath: expRel,
      };
    }

    fs.writeFileSync(
      path.join(siteLib, "metadata.json"),
      JSON.stringify({
        pluginVersion: "1.9.2",
        webpages,
        shownInTree: Object.keys(webpages),
        allFiles: Object.keys(webpages),
        attachments: [],
        fileInfo: Object.fromEntries(Object.keys(webpages).map((k) => [k, { modifiedTime: 1 }])),
        sourceToTarget: Object.fromEntries(
          Object.entries(webpages).map(([k, w]) => [w.sourcePath || k, k]),
        ),
      }),
      "utf8",
    );
  };
}

function renderInlineMock(text, allKnownMap, links) {
  let out = esc(text).replace(
    /\$\\(?:eq)?ref\{(?:eq:)?([^}]+)\}\$/g,
    (_, n) => `<div class="em-math-citation-container"><span class="em-math-citation">(${n})</span></div>`,
  );
  out = out.replace(/(?<!!)\[\[([^\]\n]+)\]\]/g, (_, rawInner) => {
    const raw = rawInner
      .replaceAll("&amp;", "&")
      .replaceAll("&gt;", ">")
      .replaceAll("&lt;", "<");
    const [targetPart, ...rest] = raw.split(/\\?\|/);
    const alias = rest[0]?.trim();
    const [filePart, ...hashes] = targetPart.trim().split("#");
    const hash = hashes.join("#");
    if (!filePart) {
      return `<a class="internal-link" href="#${esc(encodeURIComponent(hash))}" data-href="#${esc(hash)}">${esc(alias || hash)}</a>`;
    }
    const keyLower = filePart.toLowerCase().replace(/\.md$/i, "");
    const targetExp =
      allKnownMap.get(keyLower) ||
      allKnownMap.get(path.posix.basename(keyLower)) ||
      `${keyLower}.html`;
    links.push(targetExp);
    const href = hash ? `${targetExp}#${encodeURIComponent(hash)}` : targetExp;
    const display = alias || (hash ? `${filePart} > ${hash}` : filePart);
    return `<a class="internal-link" href="${esc(href)}" data-href="${esc(targetPart.trim())}" aria-label="${esc(targetPart.trim())}">${esc(display)}</a>`;
  });
  out = out.replace(/(?<!!)\[([^\]]+)\]\(([^)\n]+)\)/g, (_, label, rawHref) => {
    if (/^(?:https?:|mailto:)/i.test(rawHref)) return `<a href="${rawHref}">${label}</a>`;
    const [filePart, ...hashes] = rawHref.split("#");
    const hash = hashes.join("#");
    const keyLower = filePart.toLowerCase().replace(/\.md$/i, "");
    const targetExp = allKnownMap.get(keyLower) || `${keyLower}.html`;
    links.push(targetExp);
    const href = hash ? `${targetExp}#${encodeURIComponent(hash)}` : targetExp;
    return `<a class="internal-link" href="${esc(href)}" data-href="${esc(rawHref.replace(/\.md(?=#|$)/i, ""))}">${label}</a>`;
  });
  return out;
}
