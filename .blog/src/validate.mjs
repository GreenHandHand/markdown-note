import fs from "node:fs";
import path from "node:path";

const NAMED_ENTITIES = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
};

function decodeHtmlEntities(str) {
  return String(str ?? "").replace(/&(?:#(\d+)|#x([\da-fA-F]+)|([a-zA-Z]+));/g, (full, dec, hex, named) => {
    if (dec) return String.fromCodePoint(Number(dec));
    if (hex) return String.fromCodePoint(parseInt(hex, 16));
    const key = named?.toLowerCase();
    return Object.hasOwn(NAMED_ENTITIES, key) ? NAMED_ENTITIES[key] : full;
  });
}

export function validatePages(pages, exists, siteUrl) {
  const siteRoot = siteUrl ? new URL(siteUrl).pathname.replace(/\/+$/, "") + "/" : "/";
  const errors = [];
  const targets = new Map();
  const links = [];
  for (const [file, html] of pages) {
    const ids = new Set();
    targets.set(file, ids);
    const docUrl = "https://local.invalid/" + file;
    const baseMatch = html.match(/<base\s+[^>]*?\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/i);
    let baseUrl = docUrl;
    if (baseMatch) {
      const href = baseMatch[1] ?? baseMatch[2] ?? baseMatch[3];
      try {
        const base = new URL(decodeHtmlEntities(href), docUrl);
        if (base.origin !== "https://local.invalid") throw Error("外部 base");
        baseUrl = base.href;
      } catch {
        errors.push(file + " 无效 base " + href);
      }
    }
    for (const [tag] of html.matchAll(/<[a-z][^>]*>/gi)) {
      const isBaseTag = /^<base\b/i.test(tag);
      for (const [, name, double, single, bare] of tag.matchAll(/\s(id|href|src)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/gi)) {
        const value = double ?? single ?? bare;
        const attr = name.toLowerCase();
        if (isBaseTag && attr === "href") continue;
        const text = decodeHtmlEntities(value);
        if (attr !== "id" && /^(?:javascript|vbscript|file|obsidian|app):/i.test(text.replace(/[\s\x00-\x1f]/g, ""))) {
          errors.push(file + " 不允许的链接协议");
        }
        if (attr === "id") {
          if (ids.has(text)) errors.push(file + " 重复 ID " + text);
          ids.add(text);
        } else if (text && !/^(?:[a-z][\w+.-]*:|\/\/)/i.test(text)) {
          links.push([file, text, text.startsWith("#") ? docUrl : baseUrl]);
        }
      }
    }
    if (/<div\b[^>]*class="mermaid(?: [^"]*)?"[^>]*>\s*(?!\s*<svg\b)/i.test(html) ||
        /class="language-mermaid"/i.test(html)) errors.push(file + " Mermaid 未渲染");
    if (/<mjx-merror\b|class="[^"]*\bmath-error\b/i.test(html)) errors.push(file + " 公式未渲染");
  }
  for (const [file, text, base] of links) {
    try {
      const url = new URL(text, base);
      const prefix = file === "404.html" && url.pathname.startsWith(siteRoot) ? siteRoot : "/";
      const target = decodeURIComponent(url.pathname.slice(prefix.length)) || "index.html";
      const id = decodeURIComponent(url.hash.slice(1));
      if (!targets.has(target) && !exists(target)) errors.push(file + " 缺失文件 " + target);
      else if (id && targets.has(target) && !targets.get(target).has(id)) {
        errors.push(file + " 缺失锚点 " + target + "#" + id);
      }
    } catch {
      errors.push(file + " 无效链接 " + text);
    }
  }
  return errors;
}

export function validateOutput(dir, siteUrl) {
  const pages = new Map();
  for (const file of fs.readdirSync(dir, { recursive: true })) {
    const posixFile = String(file).replaceAll("\\", "/").normalize("NFC");
    if (/\.(?:html|json|css|xml|svg|js)$/i.test(posixFile)) {
      const text = fs.readFileSync(path.join(dir, file), "utf8");
      if (/(?:file:\/\/\/|\/(?:Users|home)\/[^/<>\s]+\/|[A-Z]:[\\/]Users[\\/]|(?:^|[/"'])\.obsidian\/)/i.test(text)) {
        throw Error("产物包含本机路径 " + posixFile);
      }
    }
    if (posixFile.endsWith(".html") && !posixFile.startsWith("posts/site-lib/")) {
      pages.set(posixFile, fs.readFileSync(path.join(dir, file), "utf8"));
    }
  }
  const errors = validatePages(pages, (file) => {
    const full = path.resolve(dir, file);
    return full.startsWith(dir + path.sep) && fs.statSync(full, { throwIfNoEntry: false })?.isFile();
  }, siteUrl);
  if (errors.length) throw Error("静态产物校验失败\n" + errors.join("\n"));
}
