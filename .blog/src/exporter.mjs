import { randomUUID, createHash } from "node:crypto";
import { installOutput, inventory, verifyOutput } from "./output.mjs";
import { inspectPlugins } from "../patches/upstream.mjs";
import { exportBatch } from "../patches/obsidian-export.mjs";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function findObsidianCli() {
  const names = process.platform === "win32" ? ["Obsidian.com", "Obsidian.exe"] : ["obsidian"];
  const candidates = process.env.OBSIDIAN_CLI ? [process.env.OBSIDIAN_CLI] : [
    ...(process.env.PATH || "").split(path.delimiter).filter(Boolean)
      .flatMap((dir) => names.map((name) => path.join(dir, name))),
    "/Applications/Obsidian.app/Contents/MacOS/Obsidian",
    ...(process.env.LOCALAPPDATA ? names.map((name) => path.join(process.env.LOCALAPPDATA, "Obsidian", name)) : []),
  ];
  for (const candidate of candidates) {
    if (!path.isAbsolute(candidate)) continue;
    try {
      fs.accessSync(candidate, fs.constants.X_OK);
      if (fs.statSync(candidate).isFile()) return candidate;
    } catch {}
  }
  return null;
}

export function runObsidianEval(cli, vaultName, code, timeoutMs = 15000) {
  const args = vaultName ? [`vault=${vaultName}`, "eval", `code=${code}`] : ["eval", `code=${code}`];
  const out = execFileSync(cli, args, {
    encoding: "utf8",
    timeout: timeoutMs,
    maxBuffer: 8 * 1024 * 1024,
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
  return out.startsWith("=>") ? out.slice(2).trim() : out;
}

export function captureLiveMathJaxCss(vaultRoot) {
  const cli = findObsidianCli();
  if (!cli) return "";
  try {
    const vaultName = path.basename(fs.realpathSync(vaultRoot));
    const css = runObsidianEval(
      cli,
      vaultName,
      "document.getElementById('MJX-CHTML-styles')?.textContent || ''",
      4000,
    );
    return css.includes("mjx-container") ? css : "";
  } catch {
    return "";
  }
}

async function runBatch(input) {
  const cli = findObsidianCli();
  if (!cli) throw Error("未找到 Obsidian CLI，请启用命令行界面或设置 OBSIDIAN_CLI");
  const vault = path.basename(input.root);
  const key = JSON.stringify("__blog_" + randomUUID());
  // Only this job can signal completion, including all attachment writes.
  const start = `(() => {
    globalThis[${key}] = "RUNNING";
    (${exportBatch})(app, ${JSON.stringify(input)}).then(
      () => globalThis[${key}] = "DONE",
      e => globalThis[${key}] = "FAILED " + e.message
    );
    return "STARTED";
  })()`;
  if (runObsidianEval(cli, vault, start, 20000) !== "STARTED") throw Error("无法确认 Obsidian 导出已启动");
  const deadline = Date.now() + 240000;
  while (Date.now() < deadline) {
    await sleep(750);
    const state = runObsidianEval(cli, vault, `(() => {
      const s = globalThis[${key}];
      if (s !== "RUNNING") delete globalThis[${key}];
      return s;
    })()`);
    if (state === "DONE") return;
    if (state !== "RUNNING") throw Error("Obsidian 导出异常，请检查插件与补丁 " + state);
  }
  throw Error("Obsidian 导出超时，已隔离本次输出，请检查 Obsidian");
}

const hash = (value) => createHash("sha256").update(JSON.stringify(value)).digest("hex");

export async function exportPublishedNotesViaObsidian({
  vaultRoot, cacheDir, targetPostsDir, notes, config, referencedAssets,
  skipExport = false, forceFullExport = false, quiet = false,
  run = runBatch, plugins = inspectPlugins(vaultRoot),
}) {
  const root = fs.realpathSync(vaultRoot);
  const current = path.join(cacheDir, "current");
  const keys = notes.map((n) => n.key).sort();
  const sources = Object.fromEntries(notes.map((n) => [n.key, n.sourceHash]));
  const environment = hash([root, keys, config?.site_title || "", plugins.digest, [...referencedAssets].sort(), String(exportBatch)]);
  let previous;
  for (const dir of [cacheDir, current]) {
    if (fs.lstatSync(dir, { throwIfNoEntry: false })?.isSymbolicLink()) throw Error("缓存目录不能是符号链接");
  }
  if (!forceFullExport && fs.existsSync(current)) {
    verifyOutput(current);
    const state = JSON.parse(fs.readFileSync(path.join(current, "state.json"), "utf8"));
    if (state.environment === environment) previous = state;
  }
  const changed = keys.filter((key) => sources[key] !== previous?.sources[key]);
  if (skipExport) {
    if (!previous || changed.length) throw Error("导出缓存缺失或已过期，请先执行 npm run build -- --full");
    fs.cpSync(path.join(current, "posts"), targetPostsDir, { recursive: true });
    return { css: previous.css };
  }
  fs.mkdirSync(cacheDir, { recursive: true });
  const scratch = fs.mkdtempSync(path.join(cacheDir, "batch-"));
  const destination = path.join(scratch, "posts");
  fs.mkdirSync(destination);
  const metadata = path.join(destination, "site-lib", "metadata.json");
  if (previous) {
    fs.cpSync(path.join(current, "posts"), destination, { recursive: true });
    const meta = JSON.parse(fs.readFileSync(metadata, "utf8"));
    for (const [file, info] of Object.entries(meta.webpages)) {
      if (!changed.includes(info.sourcePath)) continue;
      // Force the native mtime + size cache to miss, even after a Git checkout.
      if (!/^[^\\:]+\.html$/.test(file) || file.split("/").some((part) => !part || part.startsWith("."))) {
        throw Error("非法缓存路径 " + file);
      }
      fs.unlinkSync(path.join(destination, file));
      delete meta.fileInfo[file];
    }
    fs.writeFileSync(metadata, JSON.stringify(meta));
  }
  if (!quiet) console.log(`[1/3] Obsidian 原生${previous ? "增量" : "全量"}导出 ${keys.length} 篇`);
  // Leave a failed or timed-out native job isolated, never reuse it as a baseline.
  await run({ root, destination, keys, siteTitle: config.site_title, versions: plugins.versions });
  inventory(destination);
  const meta = JSON.parse(fs.readFileSync(metadata, "utf8"));
  const actual = Object.values(meta.webpages).map((w) => w.sourcePath.normalize("NFC")).sort();
  if (hash(actual) !== hash(keys) || meta.pluginVersion !== plugins.versions["webpage-html-export"]) {
    throw Error("原生导出清单或插件版本不一致，请全量重建并检查补丁");
  }
  if (run === runBatch && inspectPlugins(root).digest !== plugins.digest) {
    throw Error("导出期间插件或配置发生变化，请重新执行构建");
  }
  const css = run === runBatch ? captureLiveMathJaxCss(root) : "";
  fs.writeFileSync(path.join(scratch, "state.json"), JSON.stringify({ environment, sources, css }));
  fs.cpSync(destination, targetPostsDir, { recursive: true });
  return {
    css,
    commit: () => installOutput(scratch, current),
    discard: () => fs.rmSync(scratch, { recursive: true, force: true }),
  };
}
