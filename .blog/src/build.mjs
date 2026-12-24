import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import readline from "node:readline/promises";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import {
  createWorktreeGitReader,
  createCommitGitReader,
  createMemoryReader,
  findUntrackedPublishedNotes,
  backfillMissingMetadata,
} from "./content.mjs";
import { blogRoot, vaultRoot, loadConfig, analyzeSite, buildSite } from "./site.mjs";
const MIME_TYPES = {
  ".css": "text/css; charset=utf-8",
  ".gif": "image/gif",
  ".html": "text/html; charset=utf-8",
  ".jpeg": "image/jpeg",
  ".jpg": "image/jpeg",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ttf": "font/ttf",
  ".txt": "text/plain; charset=utf-8",
  ".webp": "image/webp",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".xml": "application/rss+xml; charset=utf-8",
};
function git(repoDir, args, allowFailure = false) {
  try {
    return execFileSync("git", ["-C", repoDir, ...args], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
  } catch (error) {
    if (allowFailure) return null;
    throw error;
  }
}
export function detectBaselineRef(repoDir, explicitBase = null) {
  if (explicitBase) {
    const sha = git(repoDir, ["rev-parse", "--verify", explicitBase], true);
    if (!sha) throw new Error(`找不到指定的基准分支或提交: ${explicitBase}`);
    return { ref: explicitBase, sha };
  }
  for (const candidate of ["refs/remotes/origin/blog", "refs/heads/blog"]) {
    const sha = git(repoDir, ["rev-parse", "--verify", candidate], true);
    if (sha) return { ref: candidate.replace(/^refs\/(?:remotes|heads)\//, ""), sha };
  }
  return null;
}
export function inspectGitWorkspace(repoDir) {
  const statusRaw = execFileSync(
    "git",
    ["-C", repoDir, "-c", "core.quotepath=false", "status", "--porcelain"],
    { encoding: "utf8" },
  );
  const dirtyLines = statusRaw
    .split("\n")
    .map((l) => l.trimEnd())
    .filter(Boolean);
  const branch = git(repoDir, ["symbolic-ref", "--short", "HEAD"], true) || "HEAD";
  const headSha = git(repoDir, ["rev-parse", "--short", "HEAD"], true) || "";
  return {
    branch,
    headSha,
    dirtyLines,
    isClean: dirtyLines.length === 0,
  };
}
export function computeReleaseDiff(current, baseline) {
  const curBySlug = new Map(current.notes.map((n) => [n.slug, n]));
  const baseBySlug = new Map((baseline?.notes || []).map((n) => [n.slug, n]));
  const added = [];
  const updated = [];
  const removed = [];
  for (const [slug, note] of curBySlug.entries()) {
    const prev = baseBySlug.get(slug);
    if (!prev) {
      added.push({ slug, title: note.post.title, key: note.key });
    } else if (prev.signature !== note.signature) {
      updated.push({ slug, title: note.post.title, key: note.key });
    }
  }
  for (const [slug, prev] of baseBySlug.entries()) {
    if (!curBySlug.has(slug)) {
      removed.push({ slug, title: prev.post.title, key: prev.key });
    }
  }
  const curAssets = current.referencedAssets || new Map();
  const baseAssets = baseline?.referencedAssets || new Map();
  const changedAssets = [];
  for (const [assetPath, hash] of curAssets.entries()) {
    if (!baseAssets.has(assetPath)) changedAssets.push({ path: assetPath, change: "+" });
    else if (baseAssets.get(assetPath) !== hash) changedAssets.push({ path: assetPath, change: "~" });
  }
  for (const [assetPath] of baseAssets.entries()) {
    if (!curAssets.has(assetPath)) changedAssets.push({ path: assetPath, change: "-" });
  }
  return {
    added,
    updated,
    removed,
    changedAssets,
    brokenRefs: current.brokenRefs || [],
    unselectedLinks: current.unselectedLinks || [],
  };
}
export function formatReleaseReport(diff, meta = {}) {
  const lines = [];
  const header = meta.baselineRef
    ? `本次发布（对比基准: ${meta.baselineRef}@${meta.baselineSha.slice(0, 7)}）`
    : "本次发布（首次整站发布）";
  lines.push(header);
  lines.push(`新增 ${diff.added.length} 篇`);
  for (const item of diff.added) lines.push(`  + ${item.title}`);
  lines.push(`更新 ${diff.updated.length} 篇`);
  for (const item of diff.updated) lines.push(`  ~ ${item.title}`);
  lines.push(`撤下 ${diff.removed.length} 篇`);
  for (const item of diff.removed) lines.push(`  - ${item.title}`);
  lines.push(`附件变更 ${diff.changedAssets.length} 个`);
  lines.push(`失效引用 ${diff.brokenRefs.length} 处`);
  for (const err of diff.brokenRefs) lines.push(`  ! ${err}`);
  if (diff.unselectedLinks.length) {
    lines.push(`未收录双链 ${diff.unselectedLinks.length} 处（已自动转为纯文本）`);
  }
  return lines.join("\n");
}
export async function runCheck({
  repoDir = vaultRoot,
  config = loadConfig(),
  patchesDir = path.join(blogRoot, "patches"),
  explicitBase = null,
  useHead = false,
} = {}) {
  const ws = inspectGitWorkspace(repoDir);
  const worktreeReader = createWorktreeGitReader(repoDir);
  const untrackedPublished = findUntrackedPublishedNotes(worktreeReader);
  const currentReader = useHead ? createCommitGitReader(repoDir, "HEAD") : worktreeReader;
  const current = await analyzeSite({ reader: currentReader, config, patchesDir });
  const baselineInfo = detectBaselineRef(repoDir, explicitBase);
  let baseline = { notes: [], referencedAssets: new Map() };
  let isFastForward = true;
  if (baselineInfo) {
    try {
      execFileSync("git", ["-C", repoDir, "merge-base", "--is-ancestor", baselineInfo.sha, "HEAD"]);
    } catch {
      isFastForward = false;
    }
    const baseReader = createCommitGitReader(repoDir, baselineInfo.sha);
    // Baseline may predate `.blog/` or have 0 published notes; analyze gracefully.
    baseline = await analyzeSite({ reader: baseReader, config, patchesDir }).catch(() => ({
      notes: [],
      referencedAssets: new Map(),
    }));
  } else {
    baseline = await analyzeSite({ reader: createMemoryReader({}), config, patchesDir });
  }
  const diff = computeReleaseDiff(current, baseline);
  return {
    workspace: ws,
    untrackedPublished,
    baselineInfo,
    isFastForward,
    current,
    diff,
    report: formatReleaseReport(diff, {
      baselineRef: baselineInfo?.ref,
      baselineSha: baselineInfo?.sha,
    }),
  };
}
export async function runRelease({
  repoDir = vaultRoot,
  config = loadConfig(),
  patchesDir = path.join(blogRoot, "patches"),
  dryRun = false,
  autoYes = false,
  explicitBase = null,
} = {}) {
  const backfilled = backfillMissingMetadata(repoDir);
  if (backfilled.length) {
    console.log("已为缺少日期或固定链接的文章补全元数据：");
    for (const item of backfilled) {
      console.log(`  * ${item.key} (date: ${item.date}, slug: ${item.slug})`);
    }
    console.log("");
  }
  const check = await runCheck({
    repoDir,
    config,
    patchesDir,
    explicitBase,
    useHead: !dryRun,
  });
  if (check.workspace.branch !== "master") {
    throw new Error(`当前分支为 ${check.workspace.branch}，请切回唯一写作分支 master 后再发布`);
  }
  if (!check.isFastForward) {
    throw new Error(
      `blog 分支存在不在 master 历史中的提交，无法快进更新（请勿直接向 blog 合并 PR 或提交）`,
    );
  }
  if (check.untrackedPublished.length) {
    console.log("警告：发现尚未加入 Git 跟踪的 publish: true 文章：");
    for (const f of check.untrackedPublished) console.log(`  ? ${f}`);
    console.log("");
  }
  if (!check.workspace.isClean) {
    const preview = check.workspace.dirtyLines.slice(0, 15).join("\n  ");
    const more =
      check.workspace.dirtyLines.length > 15
        ? `\n  ... 共 ${check.workspace.dirtyLines.length} 项未提交变更`
        : "";
    if (dryRun) {
      console.log(`提示：当前工作区有尚未提交的修改（正式发布前需先提交到 master）：\n  ${preview}${more}\n`);
    } else {
      throw new Error(
        `检测到工作区有尚未提交的修改，git push 不会包含未提交内容。请先提交后再执行发布：\n  ${preview}${more}`,
      );
    }
  }
  console.log(check.report);
  if (dryRun) return check;
  const hasChanges =
    check.diff.added.length > 0 ||
    check.diff.updated.length > 0 ||
    check.diff.removed.length > 0 ||
    check.diff.changedAssets.length > 0;
  if (!hasChanges && check.baselineInfo) {
    console.log("\n当前提交与线上 blog 分支内容一致，无需重复发布。");
    return check;
  }
  let confirmed = autoYes;
  if (!confirmed) {
    if (!process.stdin.isTTY) {
      throw new Error("非交互终端下发布请显式传入 --yes 或使用 --dry-run 检查");
    }
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    const answer = (await rl.question("\n是否继续发布？[y/N] ")).trim().toLowerCase();
    rl.close();
    confirmed = answer === "y" || answer === "yes";
  }
  if (!confirmed) {
    console.log("已取消发布。");
    return { ...check, cancelled: true };
  }
  console.log("\n正在推送 master 与快进更新 blog 分支...");
  execFileSync("git", ["-C", repoDir, "push", "origin", "master"], { stdio: "inherit" });
  execFileSync("git", ["-C", repoDir, "push", "origin", "master:blog"], { stdio: "inherit" });
  console.log("已推送至 origin/blog，GitHub Actions 将自动完成静态构建与部署。");
  return { ...check, pushed: true };
}
export async function startPreviewServer({
  outDir = path.join(blogRoot, "dist"),
  port = Number(process.env.PORT || 8790),
  host = "127.0.0.1",
} = {}) {
  const reader = createWorktreeGitReader(vaultRoot);
  const analysis = await buildSite({ outDir, reader });
  const rootReal = fs.realpathSync(outDir);
  const server = http.createServer((req, res) => {
    const rawPath = decodeURIComponent((req.url || "/").split(/[?#]/)[0]);
    const stripped = rawPath.replace(/^\/markdown-note(?=\/|$)/, "") || "/";
    const rel = stripped.endsWith("/") ? `${stripped}index.html` : stripped;
    const candidate = path.resolve(rootReal, "." + rel);
    if (!candidate.startsWith(rootReal + path.sep) && candidate !== rootReal) {
      res.writeHead(403).end("Forbidden");
      return;
    }
    if (!fs.existsSync(candidate) || !fs.statSync(candidate).isFile()) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" }).end("Not Found");
      return;
    }
    const ext = path.extname(candidate).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
      "Cache-Control": "no-cache",
    });
    fs.createReadStream(candidate).pipe(res);
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, resolve);
  });
  console.log(
    `本地预览已启动: http://${host}:${port}/ （共构建 ${analysis.posts.length} 篇已收录文章，失效引用 ${analysis.brokenRefs.length} 处）`,
  );
  return server;
}
async function cli() {
  const [cmd = "build", ...args] = process.argv.slice(2);
  const outIdx = args.indexOf("--out");
  const outDir = outIdx >= 0 ? path.resolve(args[outIdx + 1]) : path.join(blogRoot, "dist");
  const baseIdx = args.indexOf("--base");
  const explicitBase = baseIdx >= 0 ? args[baseIdx + 1] : null;
  if (cmd === "build") {
    const reader = createWorktreeGitReader(vaultRoot);
    const res = await buildSite({ outDir, reader });
    console.log(
      `构建完成: ${res.posts.length} 篇文章，${res.referencedAssets.size} 个附件 -> ${outDir}`,
    );
    if (res.brokenRefs.length) {
      console.log(`发现 ${res.brokenRefs.length} 处失效引用：`);
      for (const msg of res.brokenRefs) console.log(`  ! ${msg}`);
    }
    return;
  }
  if (cmd === "preview") {
    const portIdx = args.indexOf("--port");
    const port = portIdx >= 0 ? Number(args[portIdx + 1]) : Number(process.env.PORT || 8790);
    await startPreviewServer({ outDir, port });
    return;
  }
  if (cmd === "check") {
    const check = await runCheck({ explicitBase, useHead: args.includes("--head") });
    if (!check.workspace.isClean) {
      console.log(`工作区未提交变更: ${check.workspace.dirtyLines.length} 项`);
    }
    if (check.untrackedPublished.length) {
      console.log(`未加入 Git 跟踪的待发布文章: ${check.untrackedPublished.join(", ")}`);
    }
    console.log(check.report);
    return;
  }
  if (cmd === "release") {
    await runRelease({
      dryRun: args.includes("--dry-run"),
      autoYes: args.includes("--yes"),
      explicitBase,
    });
    return;
  }
  throw new Error(`未知命令: ${cmd}（支持 build | preview | check | release）`);
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  cli().catch((err) => {
    console.error(`错误: ${err.message}`);
    process.exit(1);
  });
}
