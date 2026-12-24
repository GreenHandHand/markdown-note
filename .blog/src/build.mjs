import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import readline from "node:readline/promises";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import {
  createWorktreeGitReader,
  createCommitGitReader,
  findUntrackedPublishedNotes,
  backfillMissingMetadata,
} from "./content.mjs";
import { blogRoot, vaultRoot, loadConfig, analyzeSite, checkPageLinks, buildSite } from "./site.mjs";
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
    ["-C", repoDir, "-c", "core.quotepath=false", "--no-optional-locks", "status", "--porcelain"],
    { encoding: "utf8" },
  );
  const dirtyLines = statusRaw
    .split("\n")
    .map((l) => l.trimEnd())
    .filter(Boolean);
  const branch = git(repoDir, ["symbolic-ref", "--short", "HEAD"], true) || "HEAD";
  const headSha = git(repoDir, ["rev-parse", "HEAD"], true) || "";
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
    siteChanged: !!baseline && JSON.stringify(current.config) !== JSON.stringify(baseline.config),
    warnings: current.warnings || [],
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
  if (diff.siteChanged) lines.push("站点配置、模板或构建代码有变更");
  for (const warning of diff.warnings || []) lines.push("  ! " + warning);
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
    lines.push(`未收录双链 ${diff.unselectedLinks.length} 组（每篇按目标名去重，均跳转至未发布提示页）`);
    for (const item of diff.unselectedLinks) lines.push("  - " + item);
  }
  return lines.join("\n");
}
export async function runCheck({
  repoDir = vaultRoot,
  config = loadConfig(),
  patchesDir = path.join(blogRoot, "patches"),
  explicitBase = null,
  useHead = false,
  remoteBaseline = undefined,
} = {}) {
  const ws = inspectGitWorkspace(repoDir);
  const worktreeReader = createWorktreeGitReader(repoDir);
  const untrackedPublished = findUntrackedPublishedNotes(worktreeReader);
  const currentReader = useHead
    ? (ws.headSha ? createCommitGitReader(repoDir, ws.headSha) : (() => { throw new Error("当前分支尚无任何 Git 提交，请先提交后再操作"); })())
    : worktreeReader;
  const currentConfig = useHead && currentReader.tracked.has(".blog/site.config.json")
    ? JSON.parse(currentReader.readText(".blog/site.config.json")) : config;
  const current = await analyzeSite({ reader: currentReader, config: currentConfig, patchesDir });
  const baselineInfo = remoteBaseline === undefined
    ? detectBaselineRef(repoDir, explicitBase) : remoteBaseline;
  let baseline = null;
  let isFastForward = true;
  if (baselineInfo) {
    try {
      execFileSync("git", ["-C", repoDir, "merge-base", "--is-ancestor", baselineInfo.sha, "HEAD"]);
    } catch {
      isFastForward = false;
    }
    const baseReader = createCommitGitReader(repoDir, baselineInfo.sha);
    try {
      const oldConfig = baseReader.tracked.has(".blog/site.config.json")
        ? JSON.parse(baseReader.readText(".blog/site.config.json")) : config;
      baseline = await analyzeSite({ reader: baseReader, config: oldConfig, patchesDir });
    } catch (error) {
      // A broken previous deployment must not prevent pushing the fix.
      current.warnings.push("旧版本无法渲染，按全站发布检查，无法列出撤稿：" + error.message);
    }
  }
  const pageErrors = checkPageLinks(current);
  const formulaErrorUrls = new Set(
    current.notes.filter((n) => n.diagnostics.formulaWarnings.size > 0).map((n) => n.post.url),
  );
  const extraPageErrors = pageErrors.filter((err) => {
    const m = err.match(/^(\S+) 公式未渲染$/);
    return !(m && formulaErrorUrls.has(m[1]));
  });
  const diff = computeReleaseDiff(current, baseline);
  diff.brokenRefs = [...diff.brokenRefs, ...extraPageErrors];
  if (baselineInfo) {
    const changes = git(repoDir, ["diff", "--name-only", baselineInfo.sha,
      ...(useHead ? [ws.headSha] : []), "--", ".blog", ".github/workflows/blog.yml"]);
    diff.siteChanged ||= !baseline || !!changes || (!useHead &&
      [...worktreeReader.untracked].some(f => f.startsWith(".blog/") || f === ".github/workflows/blog.yml"));
  }
  return {
    pageErrors,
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
  // A preview must never write metadata, fetch refs or push anything.
  let remoteBaseline;
  if (!dryRun) {
    const ws = inspectGitWorkspace(repoDir);
    if (ws.branch !== "master") {
      throw new Error(`当前分支为 ${ws.branch}，请切回唯一写作分支 master 后再发布`);
    }
    if (!ws.isClean) {
      const untrackedPub = findUntrackedPublishedNotes(createWorktreeGitReader(repoDir));
      const untrackedHint = untrackedPub.length
        ? `\n  其中尚未加入 Git 跟踪的待发布文章: ${untrackedPub.join(", ")}`
        : "";
      const preview = ws.dirtyLines.slice(0, 15).join("\n  ");
      const more = ws.dirtyLines.length > 15 ? `\n  ... 共 ${ws.dirtyLines.length} 项未提交变更` : "";
      throw new Error(
        `检测到工作区有尚未提交的修改，git push 不会包含未提交内容。请先提交后再执行发布：\n  ${preview}${more}${untrackedHint}`,
      );
    }
    if (explicitBase) throw Error("--base 仅适用于检查或预演");
    if (git(repoDir, ["remote"]).split("\n").includes("origin")) {
      const ref = git(repoDir, ["ls-remote", "--heads", "origin", "refs/heads/blog"]);
      remoteBaseline = null;
      if (ref) {
        git(repoDir, ["fetch", "--no-tags", "origin", "+refs/heads/blog:refs/remotes/origin/blog"]);
        remoteBaseline = detectBaselineRef(repoDir, "refs/remotes/origin/blog");
      }
    }
  }
  const check = await runCheck({
    repoDir,
    config,
    patchesDir,
    explicitBase,
    useHead: !dryRun,
    remoteBaseline,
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
  if (dryRun && !check.workspace.isClean) {
    const preview = check.workspace.dirtyLines.slice(0, 15).join("\n  ");
    const more =
      check.workspace.dirtyLines.length > 15
        ? `\n  ... 共 ${check.workspace.dirtyLines.length} 项未提交变更`
        : "";
    console.log(`提示：当前工作区有尚未提交的修改（正式发布前需先提交到 master）：\n  ${preview}${more}\n`);
  }
  console.log(check.report);
  if (dryRun) return check;
  if (check.pageErrors.length) throw Error("静态页面校验失败，请先解决报告中的页面错误");
  if (!git(repoDir, ["remote"]).split("\n").includes("origin")) {
    throw new Error("未配置远端仓库 origin，无法执行推送发布");
  }
  const hasChanges =
    check.diff.siteChanged ||
    check.diff.added.length > 0 ||
    check.diff.updated.length > 0 ||
    check.diff.removed.length > 0 ||
    check.diff.changedAssets.length > 0;
  if (!hasChanges && check.baselineInfo) {
    console.log("\n与 blog 分支没有发布差异。若上次部署失败，可运行 npm run redeploy。");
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
  const ready = inspectGitWorkspace(repoDir);
  if (!ready.isClean || ready.branch !== "master" || ready.headSha !== check.workspace.headSha) {
    throw Error("确认期间工作区或提交已变化，请重新检查");
  }
  console.log("\n正在推送 master 与快进更新 blog 分支...");
  execFileSync("git", ["-C", repoDir, "push", "origin", ready.headSha + ":refs/heads/master"], { stdio: "inherit" });
  execFileSync("git", ["-C", repoDir, "push", "origin", ready.headSha + ":refs/heads/blog"], { stdio: "inherit" });
  console.log("已推送至 origin/blog。部署结果请查看 GitHub Actions，失败后可运行 npm run redeploy。");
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
    let rawPath;
    try {
      rawPath = decodeURIComponent((req.url || "/").split(/[?#]/)[0]);
    } catch {
      res.writeHead(400).end("Bad Request");
      return;
    }
    const stripped = rawPath.replace(/^\/markdown-note(?=\/|$)/, "") || "/";
    const rel = stripped.endsWith("/") ? `${stripped}index.html` : stripped;
    const candidate = path.resolve(rootReal, "." + rel);
    if (!candidate.startsWith(rootReal + path.sep) && candidate !== rootReal) {
      res.writeHead(403).end("Forbidden");
      return;
    }
    if (!fs.lstatSync(candidate, { throwIfNoEntry: false })?.isFile()) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" }).end("Not Found");
      return;
    }
    const ext = path.extname(candidate).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
      "Cache-Control": "no-cache",
    });
    fs.createReadStream(candidate).on("error", () => res.destroy()).pipe(res);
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
  if (args.includes("--dry-run") && cmd !== "release") throw Error("--dry-run 仅适用于 release");
  const outIdx = args.indexOf("--out");
  const outDir = outIdx >= 0 ? path.resolve(args[outIdx + 1]) : path.join(blogRoot, "dist");
  const baseIdx = args.indexOf("--base");
  const explicitBase = baseIdx >= 0 ? args[baseIdx + 1] : null;
  if (cmd === "metadata") {
    const items = backfillMissingMetadata(vaultRoot);
    for (const item of items) console.log("已补全", item.key, item.date, item.slug);
    console.log("共补全", items.length, "篇。请检查并提交后再发布。");
    return;
  }
  if (cmd === "redeploy") {
    const remote = git(vaultRoot, ["remote", "get-url", "origin"]);
    const repo = remote.match(/github\.com[:/]([\w.-]+\/[\w.-]+?)(?:\.git)?$/)?.[1];
    if (!repo) throw Error("请在 GitHub Actions 中重新运行 blog 分支的部署工作流");
    const url = "https://github.com/" + repo + "/actions/workflows/blog.yml";
    if (!args.includes("--yes")) {
      console.log("打开 " + url + "，选择 Run workflow 和 blog 分支。");
      console.log("也可在已登录 GitHub CLI 的环境运行 npm run redeploy -- --yes");
      if (process.platform === "darwin") execFileSync("open", [url]);
      return;
    }
    execFileSync("gh", ["workflow", "run", "blog.yml", "--repo", repo, "--ref", "blog"], { stdio: "inherit" });
    console.log("已请求重新部署现有 blog 分支，请查看 " + url);
    return;
  }
  if (cmd === "build") {
    const reader = createWorktreeGitReader(vaultRoot);
    const res = await buildSite({ outDir, reader });
    console.log(
      `构建完成: ${res.posts.length} 篇文章，${res.referencedAssets.size} 个附件 -> ${outDir}`,
    );
    for (const warning of res.warnings) console.warn(warning);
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
  throw new Error(`未知命令: ${cmd}（支持 build | preview | check | metadata | release | redeploy）`);
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  cli().catch((err) => {
    console.error(`错误: ${err.message}`);
    process.exit(1);
  });
}
