import fs from "node:fs";
import http from "node:http";
import os from "node:os";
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
import {
  blogRoot,
  vaultRoot,
  loadConfig,
  analyzeSite,
  checkPageLinks,
  buildSite,
  manifestToBaseline,
} from "./site.mjs";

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
  ".wasm": "application/wasm",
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
  for (const candidate of [
    "refs/remotes/origin/gh-pages",
    "refs/heads/gh-pages",
    "refs/remotes/origin/blog",
    "refs/heads/blog",
  ]) {
    const sha = git(repoDir, ["rev-parse", "--verify", candidate], true);
    if (sha) return { ref: candidate.replace(/^refs\/(?:remotes|heads)\//, ""), sha };
  }
  return null;
}

function readManifestFromRef(repoDir, sha) {
  const raw = git(repoDir, ["cat-file", "blob", `${sha}:manifest.json`], true);
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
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
    ? ws.headSha
      ? createCommitGitReader(repoDir, ws.headSha)
      : (() => {
          throw new Error("当前分支尚无任何 Git 提交，请先提交后再操作");
        })()
    : worktreeReader;
  const currentConfig =
    useHead && currentReader.tracked.has(".blog/site.config.json")
      ? JSON.parse(currentReader.readText(".blog/site.config.json"))
      : config;
  const current = await analyzeSite({ reader: currentReader, config: currentConfig, patchesDir });
  const baselineInfo =
    remoteBaseline === undefined ? detectBaselineRef(repoDir, explicitBase) : remoteBaseline;

  let baseline = null;
  let baselineManifest = null;
  let sourceCompareSha = null;
  let isFastForward = true;

  if (baselineInfo) {
    baselineManifest = readManifestFromRef(repoDir, baselineInfo.sha);
    if (baselineManifest) {
      baseline = manifestToBaseline(baselineManifest);
      sourceCompareSha = baselineManifest.headSha || null;
      if (sourceCompareSha && git(repoDir, ["cat-file", "-t", sourceCompareSha], true) === "commit") {
        try {
          execFileSync("git", ["-C", repoDir, "merge-base", "--is-ancestor", sourceCompareSha, "HEAD"]);
        } catch {
          isFastForward = false;
        }
      }
    } else {
      sourceCompareSha = baselineInfo.sha;
      try {
        execFileSync("git", ["-C", repoDir, "merge-base", "--is-ancestor", baselineInfo.sha, "HEAD"]);
      } catch {
        isFastForward = false;
      }
      const baseReader = createCommitGitReader(repoDir, baselineInfo.sha);
      try {
        const oldConfig = baseReader.tracked.has(".blog/site.config.json")
          ? JSON.parse(baseReader.readText(".blog/site.config.json"))
          : config;
        baseline = await analyzeSite({ reader: baseReader, config: oldConfig, patchesDir });
      } catch (error) {
        current.warnings.push("旧版本无法解析，按全站发布检查，无法列出撤稿：" + error.message);
      }
    }
  }

  const pageErrors = checkPageLinks(current);
  const diff = computeReleaseDiff(current, baseline);
  diff.brokenRefs = [...diff.brokenRefs, ...pageErrors];

  if (baselineInfo) {
    let blogTreeChanged = false;
    if (sourceCompareSha && git(repoDir, ["cat-file", "-t", sourceCompareSha], true) === "commit") {
      const changes = git(
        repoDir,
        [
          "diff",
          "--name-only",
          sourceCompareSha,
          ...(useHead ? [ws.headSha] : []),
          "--",
          ".blog",
          ".github/workflows/blog.yml",
        ],
        true,
      );
      blogTreeChanged = Boolean(changes);
    }
    diff.siteChanged ||=
      !baseline ||
      blogTreeChanged ||
      (!useHead &&
        [...worktreeReader.untracked].some(
          (f) => f.startsWith(".blog/") || f === ".github/workflows/blog.yml",
        ));
  }

  return {
    pageErrors,
    workspace: ws,
    untrackedPublished,
    baselineInfo,
    baselineManifest,
    isFastForward,
    current,
    diff,
    report: formatReleaseReport(diff, {
      baselineRef: baselineInfo?.ref,
      baselineSha: baselineInfo?.sha,
    }),
  };
}

/**
 * Push `distDir` as a single-commit orphan Git tree to `origin` `refs/heads/gh-pages`
 * using a temporary `--git-dir` so `.blog/dist` stays completely free of `.git` metadata
 * and `gh-pages` never accumulates HTML history bloat.
 */
export function deployDistToGhPages({
  repoDir,
  distDir,
  headSha = "",
  remoteName = "origin",
  targetBranch = "gh-pages",
}) {
  const remoteUrl = git(repoDir, ["remote", "get-url", remoteName]);
  const userName = git(repoDir, ["config", "user.name"], true) || "Blog Publisher";
  const userEmail = git(repoDir, ["config", "user.email"], true) || "blog@localhost";
  const tmpGitDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-gh-pages-git-"));
  try {
    const g = (...args) =>
      execFileSync("git", [`--git-dir=${tmpGitDir}`, `--work-tree=${distDir}`, ...args], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      });
    g("init", "-b", targetBranch);
    g("config", "user.name", userName);
    g("config", "user.email", userEmail);
    g("add", "-A", "--", ":(exclude).DS_Store", ":(exclude)**/.DS_Store");
    const shortSha = headSha ? headSha.slice(0, 7) : new Date().toISOString().slice(0, 16);
    g("commit", "--allow-empty", "-m", `deploy blog (${shortSha})`);
    execFileSync(
      "git",
      [`--git-dir=${tmpGitDir}`, "push", "--force", remoteUrl, `HEAD:refs/heads/${targetBranch}`],
      { stdio: "inherit" },
    );
  } finally {
    fs.rmSync(tmpGitDir, { recursive: true, force: true });
  }
  git(
    repoDir,
    ["fetch", "--no-tags", remoteName, `+refs/heads/${targetBranch}:refs/remotes/${remoteName}/${targetBranch}`],
    true,
  );
}

export async function runRelease({
  repoDir = vaultRoot,
  outDir = path.join(blogRoot, "dist"),
  config = loadConfig(),
  patchesDir = path.join(blogRoot, "patches"),
  cacheDir = path.join(blogRoot, ".export-cache"),
  dryRun = false,
  autoYes = false,
  explicitBase = null,
  forceFullExport = false,
  exportPosts = null,
} = {}) {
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
        `检测到工作区有尚未提交的修改，发布前请先提交到 master：\n  ${preview}${more}${untrackedHint}`,
      );
    }
    if (explicitBase) throw Error("--base 仅适用于检查或预演");
    const remotes = (git(repoDir, ["remote"], true) || "").split("\n").filter(Boolean);
    if (remotes.includes("origin")) {
      const ghPagesRef = git(repoDir, ["ls-remote", "--heads", "origin", "refs/heads/gh-pages"], true);
      remoteBaseline = null;
      if (ghPagesRef) {
        git(repoDir, ["fetch", "--no-tags", "origin", "+refs/heads/gh-pages:refs/remotes/origin/gh-pages"]);
        remoteBaseline = detectBaselineRef(repoDir, "refs/remotes/origin/gh-pages");
      } else {
        const legacyBlogRef = git(repoDir, ["ls-remote", "--heads", "origin", "refs/heads/blog"], true);
        if (legacyBlogRef) {
          git(repoDir, ["fetch", "--no-tags", "origin", "+refs/heads/blog:refs/remotes/origin/blog"]);
          remoteBaseline = detectBaselineRef(repoDir, "refs/remotes/origin/blog");
        }
      }
      const remoteMasterRef = git(repoDir, ["ls-remote", "--heads", "origin", "refs/heads/master"], true);
      if (remoteMasterRef) {
        git(repoDir, ["fetch", "--no-tags", "origin", "+refs/heads/master:refs/remotes/origin/master"]);
        try {
          execFileSync("git", ["-C", repoDir, "merge-base", "--is-ancestor", "refs/remotes/origin/master", "HEAD"]);
        } catch {
          throw new Error("远端 origin/master 存在本地尚未拉取的提交，无法快进更新，请先 git pull --rebase");
        }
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
    throw new Error("已部署版本对应的提交不在当前 master 历史中，无法快进更新，请先同步远端仓库历史");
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
  if (!(git(repoDir, ["remote"], true) || "").split("\n").includes("origin")) {
    throw new Error("未配置远端仓库 origin，无法执行推送发布");
  }

  const hasChanges =
    forceFullExport ||
    check.diff.siteChanged ||
    check.diff.added.length > 0 ||
    check.diff.updated.length > 0 ||
    check.diff.removed.length > 0 ||
    check.diff.changedAssets.length > 0;
  if (!hasChanges && check.baselineInfo) {
    console.log("\n与线上已部署版本没有发布差异，无需重新导出（如需强制重发可附加 --full）。");
    return check;
  }

  let confirmed = autoYes;
  if (!confirmed) {
    if (!process.stdin.isTTY) {
      throw new Error("非交互终端下发布请显式传入 --yes 或使用 --dry-run 检查");
    }
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    const answer = (await rl.question("\n是否调用 Obsidian 导出并发布？[y/N] ")).trim().toLowerCase();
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

  console.log("");
  await buildSite({
    outDir,
    reader: createWorktreeGitReader(repoDir),
    config,
    patchesDir,
    cacheDir,
    forceFullExport,
    previousManifest: check.baselineManifest,
    headSha: ready.headSha,
    exportPosts,
  });

  console.log("\n正在推送 master 源码分支与单提交部署 gh-pages...");
  execFileSync("git", ["-C", repoDir, "push", "origin", ready.headSha + ":refs/heads/master"], {
    stdio: "inherit",
  });
  deployDistToGhPages({
    repoDir,
    distDir: outDir,
    headSha: ready.headSha,
  });
  console.log("发布完成！已更新 origin/master 与单提交静态站点分支 origin/gh-pages。");
  return { ...check, pushed: true };
}

export async function startPreviewServer({
  outDir = path.join(blogRoot, "dist"),
  port = Number(process.env.PORT || 8790),
  host = "127.0.0.1",
  skipExport = false,
  forceFullExport = false,
} = {}) {
  const reader = createWorktreeGitReader(vaultRoot);
  const headSha = git(vaultRoot, ["rev-parse", "HEAD"], true) || "";
  const analysis = await buildSite({
    outDir,
    reader,
    skipExport,
    forceFullExport,
    headSha,
  });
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
  const skipExport = args.includes("--skip-export");
  const forceFullExport = args.includes("--full") || args.includes("--full-export");

  if (cmd === "metadata") {
    const items = backfillMissingMetadata(vaultRoot);
    for (const item of items) console.log("已补全", item.key, item.date, item.slug);
    console.log("共补全", items.length, "篇。请检查并提交后再发布。");
    return;
  }
  if (cmd === "redeploy") {
    if (!fs.existsSync(path.join(outDir, "index.html"))) {
      throw new Error("未找到本地构建产物 dist/index.html，请先运行 npm run build 或 npm run release");
    }
    const headSha = git(vaultRoot, ["rev-parse", "HEAD"], true) || "";
    deployDistToGhPages({ repoDir: vaultRoot, distDir: outDir, headSha });
    console.log("已将本地 dist 重新单提交推送至 origin/gh-pages。");
    return;
  }
  if (cmd === "build") {
    const reader = createWorktreeGitReader(vaultRoot);
    const headSha = git(vaultRoot, ["rev-parse", "HEAD"], true) || "";
    const baseInfo = detectBaselineRef(vaultRoot);
    const previousManifest = baseInfo ? readManifestFromRef(vaultRoot, baseInfo.sha) : null;
    const res = await buildSite({
      outDir,
      reader,
      skipExport,
      forceFullExport,
      previousManifest,
      headSha,
    });
    console.log(
      `构建完成: ${res.posts.length} 篇文章，${res.referencedAssets.size} 个附件 -> ${outDir}`,
    );
    for (const warning of res.warnings) console.warn("提示:", warning);
    if (res.brokenRefs.length) {
      console.log(`发现 ${res.brokenRefs.length} 处失效引用：`);
      for (const msg of res.brokenRefs) console.log(`  ! ${msg}`);
    }
    return;
  }
  if (cmd === "preview") {
    const portIdx = args.indexOf("--port");
    const port = portIdx >= 0 ? Number(args[portIdx + 1]) : Number(process.env.PORT || 8790);
    await startPreviewServer({ outDir, port, skipExport, forceFullExport });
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
      outDir,
      dryRun: args.includes("--dry-run"),
      autoYes: args.includes("--yes"),
      explicitBase,
      forceFullExport,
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
