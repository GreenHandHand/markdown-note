import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
const MAX_ASSET_BYTES = 12 * 1024 * 1024;
const ALLOWED_EXTS = new Set(["svg", "png", "jpg", "jpeg", "gif", "webp", "avif"]);
function candidatePaths(noteKey, rawTarget) {
  const cleanTarget = rawTarget.split("#")[0].trim().replace(/^\.\//, "");
  if (!cleanTarget || cleanTarget.includes("..") || /^(?:\/|[a-z][a-z0-9+.-]*:)/i.test(cleanTarget)) {
    return [];
  }
  const noteDir = path.posix.dirname(noteKey);
  const isExcalidraw = /\.excalidraw(?:\.md)?$/i.test(cleanTarget);
  const candidates = [];
  const pushUnique = (p) => {
    const norm = path.posix.normalize(p);
    if (!norm.startsWith("..") && !candidates.includes(norm)) candidates.push(norm);
  };
  if (isExcalidraw) {
    const stem = cleanTarget.replace(/\.excalidraw(?:\.md)?$/i, "");
    const baseStem = path.posix.basename(stem);
    const suffixes = [".excalidraw.svg", ".svg", ".excalidraw.png", ".png"];
    for (const suffix of suffixes) {
      if (stem.includes("/")) pushUnique(stem + suffix);
      if (noteDir !== ".") pushUnique(path.posix.join(noteDir, baseStem + suffix));
      pushUnique(path.posix.join("97_Excalidraw", baseStem + suffix));
      pushUnique(path.posix.join("98_Assets", baseStem + suffix));
    }
    return candidates;
  }
  const ext = path.posix.extname(cleanTarget).slice(1).toLowerCase();
  if (!ALLOWED_EXTS.has(ext)) return [];
  const strippedAssets = cleanTarget.replace(/^(?:98_)?Assets\//i, "");
  if (cleanTarget.includes("/")) pushUnique(cleanTarget);
  if (!/^(?:98_)?Assets\//i.test(cleanTarget) && noteDir !== ".") {
    pushUnique(path.posix.join(noteDir, cleanTarget));
  }
  pushUnique(path.posix.join("98_Assets", strippedAssets));
  pushUnique(path.posix.join("97_Excalidraw", path.posix.basename(cleanTarget)));
  return candidates;
}
export function createAssetResolver(reader) {
  // trackedPath -> { trackedPath, ext, hash, fileName, buffer }
  const resolvedCache = new Map();
  function lookup(noteKey, rawTarget) {
    const candidates = candidatePaths(noteKey, rawTarget);
    for (const candidate of candidates) {
      const trackedPath = reader.resolveTrackedPath(candidate);
      if (!trackedPath) continue;
      if (resolvedCache.has(trackedPath)) {
        return { status: "ok", asset: resolvedCache.get(trackedPath) };
      }
      const buffer = reader.readBuffer(trackedPath);
      if (buffer.length > MAX_ASSET_BYTES) {
        throw new Error(`图片或附件超过 12 MB 限制 · ${trackedPath}`);
      }
      const ext = path.posix.extname(trackedPath).slice(1).toLowerCase();
      const hash = createHash("sha256").update(buffer).digest("hex").slice(0, 16);
      const fileName = `${hash}.${ext}`;
      const asset = {
        trackedPath,
        ext,
        hash,
        fileName,
        buffer,
        readerUrl: `../assets/media/${fileName}`,
      };
      resolvedCache.set(trackedPath, asset);
      return { status: "ok", asset };
    }
    for (const candidate of candidates) {
      const untrackedPath = reader.resolveUntrackedPath(candidate);
      if (untrackedPath) {
        return { status: "untracked", path: untrackedPath };
      }
    }
    return { status: "missing" };
  }
  return {
    lookup,
    emitAssets(outDir) {
      if (!resolvedCache.size) return;
      const mediaDir = path.join(outDir, "assets", "media");
      fs.mkdirSync(mediaDir, { recursive: true });
      const written = new Set();
      for (const asset of resolvedCache.values()) {
        if (written.has(asset.fileName)) continue;
        fs.writeFileSync(path.join(mediaDir, asset.fileName), asset.buffer);
        written.add(asset.fileName);
      }
    },
    getReferencedMap() {
      const map = new Map();
      for (const [trackedPath, asset] of resolvedCache.entries()) {
        map.set(trackedPath, asset.hash);
      }
      return map;
    },
  };
}
