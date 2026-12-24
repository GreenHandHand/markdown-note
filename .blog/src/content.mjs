import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import yaml from "js-yaml";
const IGNORED_TOP_DIRS = new Set([
  "97_Excalidraw",
  "98_Assets",
  "xx_template",
  "node_modules",
  "temp",
  "日记",
  "0-临时",
]);
const toPosixNfc = (p) => p.replaceAll("\\", "/").normalize("NFC");
const sha256Hex = (buf) => createHash("sha256").update(buf).digest("hex");
export function todayShanghai(now = new Date()) {
  return new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Shanghai" }).format(now);
}
export function isNoteCandidate(relPath) {
  const rel = toPosixNfc(relPath);
  if (!rel || rel.startsWith(".")) return false;
  const top = rel.split("/")[0];
  if (top.startsWith(".") || IGNORED_TOP_DIRS.has(top)) return false;
  return /\.md$/i.test(rel) && !/\.excalidraw\.md$/i.test(rel);
}
export function generateSlug(key, title, takenSlugs = new Set()) {
  const toAsciiSlug = (s) =>
    String(s || "")
      .trim()
      .normalize("NFKD")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "");
  const fileStem = path.posix.basename(key, ".md").trim();
  const rawTitle = String(title || fileStem).trim();
  const titleAscii = toAsciiSlug(rawTitle);
  const stemAscii = toAsciiSlug(fileStem);
  let base;
  if (/^[\x00-\x7f]+$/.test(rawTitle) && titleAscii.length >= 2) {
    base = titleAscii;
  } else if (/^[\x00-\x7f]+$/.test(fileStem) && stemAscii.length >= 2) {
    base = stemAscii;
  } else {
    base = sha256Hex(toPosixNfc(key)).slice(0, 16);
  }
  let candidate = base;
  let n = 2;
  while (takenSlugs.has(candidate)) {
    candidate = `${base}-${n++}`;
  }
  return candidate;
}
export function withoutComments(body, key) {
  if (!body.includes("%%")) return body;
  let hidden = false;
  let fence = null;
  const lines = body.split("\n").map((line) => {
    if (fence) {
      if (fence.test(line)) fence = null;
      return line;
    }
    const opening = !hidden && line.match(/^ {0,3}(`{3,}|~{3,})/);
    if (opening) {
      fence = new RegExp(`^ {0,3}${opening[1][0]}{${opening[1].length},}\\s*$`);
      return line;
    }
    let result = "";
    let start = 0;
    while (start < line.length) {
      if (hidden) {
        const end = line.indexOf("%%", start);
        if (end < 0) break;
        hidden = false;
        start = end + 2;
        continue;
      }
      const match = /`+|%%/g;
      match.lastIndex = start;
      const marker = match.exec(line);
      if (!marker) return result + line.slice(start);
      result += line.slice(start, marker.index);
      start = match.lastIndex;
      if (marker[0] === "%%") {
        hidden = true;
      } else {
        const end = line.indexOf(marker[0], start);
        if (end >= 0) start = end + marker[0].length;
        result += line.slice(marker.index, start);
      }
    }
    return result;
  });
  if (hidden) throw new Error(`${key} 有未闭合的 %% 注释，请检查后重试`);
  return lines.join("\n");
}
export function parseFrontmatter(rawMarkdown, key) {
  let body = String(rawMarkdown).replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  let meta = {};
  if (/^---[ \t]*\n/.test(body)) {
    const match = body.match(/^---[ \t]*\n([\s\S]*?)^---[ \t]*(?:\n|$)/m);
    if (!match) throw new Error(`${key} 缺少 YAML 结束标记 ---`);
    meta = yaml.load(match[1], { schema: yaml.JSON_SCHEMA }) ?? {};
    body = body.slice(match[0].length);
    if (typeof meta !== "object" || Array.isArray(meta)) {
      throw new Error(`${key} 文章属性格式无效`);
    }
  }
  for (const field of ["publish", "pinned", "comments", "draft"]) {
    if (field in meta && meta[field] !== null && typeof meta[field] !== "boolean") {
      throw new Error(`${key} 的 ${field} 属性需要布尔值 true 或 false`);
    }
  }
  return { meta, body };
}
function validateDate(dateVal, key) {
  const date =
    dateVal instanceof Date ? dateVal.toISOString().slice(0, 10) : String(dateVal ?? "").trim();
  if (
    !/^\d{4}-\d{2}-\d{2}$/.test(date) ||
    !Number.isFinite(Date.parse(date)) ||
    new Date(date).toISOString().slice(0, 10) !== date
  ) {
    throw new Error(`${key} 缺少有效的 date 属性（格式应为 YYYY-MM-DD）`);
  }
  return date;
}
function validateSlug(slugVal, key) {
  const slug = String(slugVal ?? "").trim();
  if (!/^[a-z0-9][a-z0-9-]*$/.test(slug)) {
    throw new Error(`${key} 缺少有效的 slug 属性（仅允许小写字母、数字和连字符）`);
  }
  return slug;
}
export function createWorktreeGitReader(repoDir) {
  const root = fs.realpathSync(repoDir);
  const rawTracked = execFileSync("git", ["-C", root, "-c", "core.quotepath=false", "ls-files", "-z"], {
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  const rawUntracked = execFileSync(
    "git",
    ["-C", root, "-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard", "-z"],
    { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 },
  );
  const trackedMap = new Map();
  for (const entry of rawTracked.split("\0")) {
    if (!entry) continue;
    const full = path.join(root, entry);
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      trackedMap.set(toPosixNfc(entry), entry);
    }
  }
  const untrackedMap = new Map();
  for (const entry of rawUntracked.split("\0")) {
    if (!entry) continue;
    const full = path.join(root, entry);
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      untrackedMap.set(toPosixNfc(entry), entry);
    }
  }
  const lowerTracked = new Map([...trackedMap.keys()].map((k) => [k.toLowerCase(), k]));
  const lowerUntracked = new Map([...untrackedMap.keys()].map((k) => [k.toLowerCase(), k]));
  return {
    kind: "worktree",
    root,
    tracked: new Set(trackedMap.keys()),
    untracked: new Set(untrackedMap.keys()),
    resolveTrackedPath(rel) {
      const nfc = toPosixNfc(rel);
      return trackedMap.has(nfc) ? nfc : lowerTracked.get(nfc.toLowerCase()) || null;
    },
    resolveUntrackedPath(rel) {
      const nfc = toPosixNfc(rel);
      return untrackedMap.has(nfc) ? nfc : lowerUntracked.get(nfc.toLowerCase()) || null;
    },
    readText(rel) {
      const actual = trackedMap.get(toPosixNfc(rel)) ?? untrackedMap.get(toPosixNfc(rel));
      if (!actual) throw new Error(`文件不在 Git 输入范围内: ${rel}`);
      return fs.readFileSync(path.join(root, actual), "utf8");
    },
    readBuffer(rel) {
      const actual = trackedMap.get(toPosixNfc(rel));
      if (!actual) throw new Error(`附件不在 Git 已跟踪范围内: ${rel}`);
      return fs.readFileSync(path.join(root, actual));
    },
  };
}
export function createCommitGitReader(repoDir, rev) {
  const root = fs.realpathSync(repoDir);
  const rawTree = execFileSync(
    "git",
    ["-C", root, "-c", "core.quotepath=false", "ls-tree", "-r", "--name-only", "-z", rev],
    { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 },
  );
  const trackedMap = new Map();
  for (const entry of rawTree.split("\0")) {
    if (entry) trackedMap.set(toPosixNfc(entry), entry);
  }
  const lowerTracked = new Map([...trackedMap.keys()].map((k) => [k.toLowerCase(), k]));
  return {
    kind: "commit",
    rev,
    root,
    tracked: new Set(trackedMap.keys()),
    untracked: new Set(),
    resolveTrackedPath(rel) {
      const nfc = toPosixNfc(rel);
      return trackedMap.has(nfc) ? nfc : lowerTracked.get(nfc.toLowerCase()) || null;
    },
    resolveUntrackedPath() {
      return null;
    },
    readText(rel) {
      return this.readBuffer(rel).toString("utf8");
    },
    readBuffer(rel) {
      const actual = trackedMap.get(toPosixNfc(rel));
      if (!actual) throw new Error(`提交 ${rev} 中不存在文件: ${rel}`);
      return execFileSync("git", ["-C", root, "cat-file", "blob", `${rev}:${actual}`], {
        maxBuffer: 32 * 1024 * 1024,
      });
    },
  };
}
export function createMemoryReader(trackedFiles = {}, untrackedFiles = {}) {
  const trackedMap = new Map();
  for (const [k, v] of Object.entries(trackedFiles)) {
    trackedMap.set(toPosixNfc(k), Buffer.isBuffer(v) ? v : Buffer.from(String(v), "utf8"));
  }
  const untrackedMap = new Map();
  for (const [k, v] of Object.entries(untrackedFiles)) {
    untrackedMap.set(toPosixNfc(k), Buffer.isBuffer(v) ? v : Buffer.from(String(v), "utf8"));
  }
  const lowerTracked = new Map([...trackedMap.keys()].map((k) => [k.toLowerCase(), k]));
  const lowerUntracked = new Map([...untrackedMap.keys()].map((k) => [k.toLowerCase(), k]));
  return {
    kind: "memory",
    tracked: new Set(trackedMap.keys()),
    untracked: new Set(untrackedMap.keys()),
    resolveTrackedPath(rel) {
      const nfc = toPosixNfc(rel);
      return trackedMap.has(nfc) ? nfc : lowerTracked.get(nfc.toLowerCase()) || null;
    },
    resolveUntrackedPath(rel) {
      const nfc = toPosixNfc(rel);
      return untrackedMap.has(nfc) ? nfc : lowerUntracked.get(nfc.toLowerCase()) || null;
    },
    readText(rel) {
      const buf = trackedMap.get(toPosixNfc(rel)) ?? untrackedMap.get(toPosixNfc(rel));
      if (!buf) throw new Error(`内存中不存在文件: ${rel}`);
      return buf.toString("utf8");
    },
    readBuffer(rel) {
      const buf = trackedMap.get(toPosixNfc(rel));
      if (!buf) throw new Error(`未跟踪的附件: ${rel}`);
      return buf;
    },
  };
}
/**
 * Strictly filter `meta.publish === true && meta.draft !== true` BEFORE
 * any indexing, link resolution, backlink graph, search data, or RSS generation.
 */
export function loadPublishedNotes(reader) {
  const published = [];
  const slugOwner = new Map();
  for (const key of [...reader.tracked].sort()) {
    if (!isNoteCandidate(key)) continue;
    const raw = reader.readText(key);
    const { meta, body } = parseFrontmatter(raw, key);
    if (meta.publish !== true || meta.draft === true) continue;
    const date = validateDate(meta.date, key);
    const slug = validateSlug(meta.slug, key);
    if (slugOwner.has(slug)) {
      throw new Error(`文章 slug "${slug}" 重复：${slugOwner.get(slug)} 与 ${key}`);
    }
    slugOwner.set(slug, key);
    published.push({
      key,
      meta,
      date,
      slug,
      rawBody: withoutComments(body, key),
      contentHash: sha256Hex(raw).slice(0, 16),
    });
  }
  return published;
}
export function findUntrackedPublishedNotes(reader) {
  const found = [];
  for (const key of [...reader.untracked].sort()) {
    if (!isNoteCandidate(key)) continue;
    try {
      const { meta } = parseFrontmatter(reader.readText(key), key);
      if (meta.publish === true && meta.draft !== true) found.push(key);
    } catch {
      found.push(key);
    }
  }
  return found;
}
/**
 * One-time metadata backfill for `publish: true` notes missing `date` or `slug`.
 * Preserves existing CRLF/LF line endings and YAML lines verbatim.
 */
export function backfillMissingMetadata(repoDir, dateDefault = todayShanghai()) {
  const reader = createWorktreeGitReader(repoDir);
  const allCandidates = [...reader.tracked, ...reader.untracked]
    .filter(isNoteCandidate)
    .sort();
  const takenSlugs = new Set();
  const pending = [];
  for (const key of allCandidates) {
    const full = path.join(repoDir, key);
    if (!fs.existsSync(full)) continue;
    const raw = fs.readFileSync(full, "utf8");
    const { meta, body } = parseFrontmatter(raw, key);
    if (meta.publish !== true || meta.draft === true) continue;
    if (meta.slug && /^[a-z0-9][a-z0-9-]*$/.test(String(meta.slug).trim())) {
      takenSlugs.add(String(meta.slug).trim());
    }
    if (!meta.date || !meta.slug) {
      pending.push({ key, full, raw, meta, body });
    }
  }
  const updated = [];
  for (const item of pending) {
    const eol = item.raw.includes("\r\n") ? "\r\n" : "\n";
    const heading = item.body.match(/^\s*#\s+([^\n]+)/);
    const title = String(item.meta.title || heading?.[1] || path.posix.basename(item.key, ".md")).trim();
    const extra = [];
    const date = item.meta.date
      ? validateDate(item.meta.date, item.key)
      : dateDefault;
    if (!item.meta.date) extra.push(`date: ${date}`);
    let slug = item.meta.slug ? String(item.meta.slug).trim() : "";
    if (!slug) {
      slug = generateSlug(item.key, title, takenSlugs);
      takenSlugs.add(slug);
      extra.push(`slug: ${slug}`);
    }
    const fmMatch = item.raw.match(/^(---[ \t]*\r?\n)([\s\S]*?)(^---[ \t]*(?:\r?\n|$))/m);
    if (!fmMatch) continue;
    const inner = fmMatch[2].replace(/\r?\n$/, "");
    const nextRaw =
      fmMatch[1] +
      inner +
      eol +
      extra.join(eol) +
      eol +
      fmMatch[3] +
      item.raw.slice(fmMatch[0].length);
    fs.writeFileSync(item.full, nextRaw, "utf8");
    updated.push({ key: item.key, date, slug });
  }
  return updated;
}
