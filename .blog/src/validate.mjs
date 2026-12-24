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

export function validatePages(pages, exists) {
  const errors = [];
  const targets = new Map();
  const links = [];
  for (const [file, html] of pages) {
    const ids = new Set();
    targets.set(file, ids);
    const docUrl = "https://local.invalid/" + file;
    const baseMatch = html.match(/<base\s+[^>]*href="([^"]*)"/i);
    let baseUrl = docUrl;
    if (baseMatch) {
      try {
        baseUrl = new URL(decodeHtmlEntities(baseMatch[1]), docUrl).href;
      } catch {
        errors.push(file + " 无效 base " + baseMatch[1]);
      }
    }
    for (const [tag] of html.matchAll(/<[a-z][^>]*>/gi)) {
      const isBaseTag = /^<base\b/i.test(tag);
      for (const [, attr, value] of tag.matchAll(/\s(id|href|src)="([^"]*)"/gi)) {
        if (isBaseTag && attr.toLowerCase() === "href") continue;
        const text = decodeHtmlEntities(value);
        if (attr === "id") {
          if (ids.has(text)) errors.push(file + " 重复 ID " + text);
          ids.add(text);
        } else if (text && !/^(?:[a-z][\w+.-]*:|\/\/)/i.test(text)) {
          links.push([file, text, text.startsWith("#") ? docUrl : baseUrl]);
        }
      }
    }
    if (html.includes('class="math-error"')) errors.push(file + " 公式未渲染");
  }
  for (const [file, text, base] of links) {
    try {
      const url = new URL(text, base);
      const target = decodeURIComponent(url.pathname.slice(1)) || "index.html";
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

export function validateOutput(dir) {
  const pages = new Map();
  for (const file of fs.readdirSync(dir, { recursive: true })) {
    const posixFile = String(file).replaceAll("\\", "/").normalize("NFC");
    if (posixFile.endsWith(".html") && !posixFile.startsWith("posts/site-lib/")) {
      pages.set(posixFile, fs.readFileSync(path.join(dir, file), "utf8"));
    }
  }
  const errors = validatePages(pages, (file) => {
    const full = path.resolve(dir, file);
    return full.startsWith(dir + path.sep) && fs.statSync(full, { throwIfNoEntry: false })?.isFile();
  });
  if (errors.length) throw Error("静态产物校验失败\n" + errors.join("\n"));
}
