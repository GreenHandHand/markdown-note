import { inspectPlugins } from "../patches/upstream.mjs";
import { verifyOutput } from "./output.mjs";
import { validateOutput } from "./validate.mjs";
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
  fingerprint,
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

export function pagesRemote() {
  const name = process.env.BLOG_PAGES_REMOTE || "origin";
  if (!/^[a-zA-Z0-9][\w.-]*$/.test(name) || name.includes("..")) throw Error("无效的 Pages 远端名称");
  return name;
}

export function detectBaselineRef(repoDir, explicitBase = null) {
  if (explicitBase) {
    const sha = git(repoDir, ["rev-parse", "--verify", explicitBase], true);
    if (!sha) throw new Error(`找不到指定的基准分支或提交: ${explicitBase}`);
    return { ref: explicitBase, sha };
  }
  for (const candidate of [
    `refs/remotes/${pagesRemote()}/gh-pages`,
    ...(pagesRemote() === "origin"
      ? ["refs/heads/gh-pages", "refs/remotes/origin/blog", "refs/heads/blog"] : []),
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

function fetchRemoteBaselineManifest(repoDir, approvedUrl, branch, displayRef) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-gh-pages-meta-"));
  const env = { ...process.env, GIT_ALLOW_PROTOCOL: "file:ssh:https:http:git" };
  try {
    const g = (args) =>
      execFileSync("git", [`--git-dir=${tmpDir}`, ...args], {
        env,
        cwd: repoDir,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      }).trim();
    g(["init", "-q"]);
    g(["fetch", "-q", "--filter=blob:none", "--depth=1", "--no-tags", "--", approvedUrl, `+${branch}:refs/heads/gh-pages`]);
    const sha = g(["rev-parse", "--verify", "refs/heads/gh-pages^{commit}"]);
    let manifest = null;
    try {
      manifest = JSON.parse(g(["cat-file", "blob", "refs/heads/gh-pages:manifest.json"]));
    } catch {}
    return { ref: displayRef, sha, manifest };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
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
  const currentKeys = new Set();
  for (const [assetPath, hash] of curAssets.entries()) {
    const key = baseline?.hashedAssets ? fingerprint(assetPath) : assetPath;
    currentKeys.add(key);
    if (!baseAssets.has(key)) changedAssets.push({ path: assetPath, change: "+" });
    else if (baseAssets.get(key) !== hash) changedAssets.push({ path: assetPath, change: "~" });
  }
  for (const [assetPath] of baseAssets.entries()) {
    if (!currentKeys.has(assetPath)) changedAssets.push({ path: assetPath, change: "-" });
  }
  return {
    added,
    updated,
    removed,
    changedAssets,
    siteChanged: !!baseline && fingerprint(current.config) !== (baseline.configHash || fingerprint(baseline.config)),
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
  if (repoDir === vaultRoot) inspectPlugins(repoDir);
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
    baselineManifest = baselineInfo.manifest ?? readManifestFromRef(repoDir, baselineInfo.sha);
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
        ],
        true,
      );
      blogTreeChanged = Boolean(changes);
    }
    diff.siteChanged ||=
      !baseline ||
      blogTreeChanged ||
      (!useHead && [...worktreeReader.untracked].some((f) => f.startsWith(".blog/")));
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

function deployDistToGhPages({ repoDir, distDir, headSha, remoteName, approvedUrl, expectedSha, siteUrl, showProgress = false }) {
  if (pagesUrl(repoDir, remoteName) !== approvedUrl) throw Error("发布远端已变化，请重新检查");
  verifyOutput(distDir);
  validateOutput(distDir, siteUrl);
  const manifest = JSON.parse(fs.readFileSync(path.join(distDir, "manifest.json"), "utf8"));
  if (manifest.version !== 2 || manifest.headSha !== headSha || !fs.existsSync(path.join(distDir, ".nojekyll"))) {
    throw Error("发布产物与确认的版本不一致");
  }
  const tmpGitDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-gh-pages-git-"));
  const env = { ...process.env };
  for (const key of ["AUTHOR", "COMMITTER"]) {
    env[`GIT_${key}_NAME`] = "Blog Publisher";
    env[`GIT_${key}_EMAIL`] = "blog@localhost";
  }
  try {
    const g = (args, inheritStderr = false) =>
      execFileSync("git", [`--git-dir=${tmpGitDir}`, `--work-tree=${distDir}`, ...args], {
        env,
        cwd: repoDir,
        encoding: "utf8",
        stdio: ["ignore", "pipe", inheritStderr ? "inherit" : "pipe"],
      });
    g(["init", "-b", "gh-pages"]);
    g(["config", "core.autocrlf", "false"]);
    g(["add", "-f", "-A", "--", ":(exclude).blog-output-v1", ":(exclude).DS_Store", ":(exclude)**/.DS_Store"]);
    g(["commit", "--no-gpg-sign", "-m", `deploy blog (${headSha.slice(0, 7)})`]);
    verifyOutput(distDir);
    if (showProgress) {
      console.log(`[4/4] 正在推送静态站点至 ${remoteName}/gh-pages...`);
    }
    try {
      g(
        [
          "push",
          ...(showProgress ? ["--progress"] : []),
          `--force-with-lease=refs/heads/gh-pages:${expectedSha}`,
          "--",
          approvedUrl,
          "HEAD:refs/heads/gh-pages",
        ],
        showProgress,
      );
    } catch (error) {
      const detail = String(error.stderr || "").replaceAll(approvedUrl, remoteName);
      throw Error(`推送失败，请检查远端是否已更新及发布权限。\n${detail}`);
    }
    try {
      execFileSync(
        "git",
        ["-C", repoDir, "fetch", "--no-tags", tmpGitDir, `+refs/heads/gh-pages:refs/remotes/${remoteName}/gh-pages`],
        {
          env: { ...env, GIT_ALLOW_PROTOCOL: "file" },
          encoding: "utf8",
          stdio: ["ignore", "pipe", "pipe"],
        },
      );
    } catch {
      git(repoDir, ["fetch", "--depth=1", "--no-tags", remoteName, `+refs/heads/gh-pages:refs/remotes/${remoteName}/gh-pages`], true);
    }
  } finally {
    fs.rmSync(tmpGitDir, { recursive: true, force: true });
  }
}

function pagesUrl(repoDir, remoteName) {
  const url = git(repoDir, ["remote", "get-url", remoteName]);
  if (git(repoDir, ["remote", "get-url", "--push", "--all", remoteName]) !== url) {
    throw Error("Pages 远端读取和推送地址必须一致，请单独配置一个远端");
  }
  return url;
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
  const remoteName = pagesRemote();
  let remoteBaseline, approvedUrl;
  let expectedSha = "";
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
    approvedUrl = pagesUrl(repoDir, remoteName);
    const branch = "refs/heads/gh-pages";
    const ref = `refs/remotes/${remoteName}/gh-pages`;
    const advertised = git(repoDir, ["ls-remote", "--heads", remoteName, branch]);
    remoteBaseline = null;
    if (advertised) {
      expectedSha = advertised.split(/\s+/)[0];
      const cachedSha = git(repoDir, ["rev-parse", "--verify", `${ref}^{commit}`], true);
      if (cachedSha === expectedSha) {
        remoteBaseline = detectBaselineRef(repoDir, ref);
      } else {
        remoteBaseline = fetchRemoteBaselineManifest(repoDir, approvedUrl, branch, `${remoteName}/gh-pages`);
      }
      const manifest = remoteBaseline.manifest ?? readManifestFromRef(repoDir, remoteBaseline.sha);
      if (remoteBaseline.sha !== expectedSha || ![1, 2].includes(manifest?.version) ||
          !Array.isArray(manifest.notes) || !/^[a-f0-9]{40,64}$/.test(manifest.headSha)) {
        throw Error("gh-pages 已变化或不是本博客的部署分支，停止发布");
      }
      remoteBaseline.manifest = manifest;
    }
    if (git(repoDir, ["remote"]).split("\n").includes("origin") &&
        git(repoDir, ["ls-remote", "--heads", "origin", "refs/heads/master"])) {
      git(repoDir, ["fetch", "--no-tags", "origin", "+refs/heads/master:refs/remotes/origin/master"]);
      if (git(repoDir, ["merge-base", "--is-ancestor", "refs/remotes/origin/master", "HEAD"], true) === null) {
        throw Error("origin/master 有未同步的提交，请先同步笔记库");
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
  if (!dryRun && check.baselineManifest && git(repoDir, ["cat-file", "-t", check.baselineManifest.headSha], true) !== "commit") {
    throw Error("本机缺少上次部署的源提交，请先同步完整的笔记仓库历史");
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
  if (check.untrackedPublished.length) throw Error("未跟踪的待发布文章会被漏掉，请先提交或撤销发布标记");
  if (check.pageErrors.length) throw Error("静态页面校验失败，请先解决报告中的页面错误");
  console.log(`目标 ${remoteName}/gh-pages，仅推送静态站点，当前版本 ${expectedSha || "首次部署"}`);
  const hasChanges =
    forceFullExport ||
    check.baselineManifest?.version !== 2 ||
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
    let answer = "";
    try {
      answer = (await rl.question("\n是否调用 Obsidian 导出并发布？[y/N] ")).trim().toLowerCase();
    } finally {
      rl.close();
      process.stdin.pause();
    }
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

  const after = inspectGitWorkspace(repoDir);
  if (!after.isClean || after.headSha !== ready.headSha || after.branch !== ready.branch) {
    throw Error("导出期间工作区发生变化，停止发布");
  }
  deployDistToGhPages({
    siteUrl: config.site_url,
    repoDir,
    distDir: outDir,
    headSha: ready.headSha,
    remoteName,
    approvedUrl,
    expectedSha,
    showProgress: Boolean(!autoYes && process.stderr.isTTY),
  });
  console.log(`已更新 ${remoteName}/gh-pages。`);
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
  const prefix = new URL(analysis.config.site_url).pathname.replace(/\/+$/, "");
  const rootReal = fs.realpathSync(outDir);
  const notFound = fs.readFileSync(path.join(rootReal, "404.html"));
  const server = http.createServer((req, res) => {
    let rawPath;
    try {
      rawPath = decodeURIComponent((req.url || "/").split(/[?#]/)[0]);
    } catch {
      res.writeHead(400).end("Bad Request");
      return;
    }
    const stripped = rawPath.startsWith(prefix + "/") || rawPath === prefix ? rawPath.slice(prefix.length) || "/" : rawPath;
    const rel = stripped.endsWith("/") ? `${stripped}index.html` : stripped;
    const candidate = path.resolve(rootReal, "." + rel);
    if (!candidate.startsWith(rootReal + path.sep) && candidate !== rootReal) {
      res.writeHead(403).end("Forbidden");
      return;
    }
    if (!fs.lstatSync(candidate, { throwIfNoEntry: false })?.isFile() || !fs.realpathSync(candidate).startsWith(rootReal + path.sep)) {
      res.writeHead(404, { "Content-Type": MIME_TYPES[".html"], "Cache-Control": "no-cache" }).end(notFound);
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

export async function setupGiscus({
  repo,
  categoryName = "Announcements",
  configPath = path.join(blogRoot, "site.config.json"),
  outDir = path.join(blogRoot, "dist"),
} = {}) {
  if (!repo || !/^[\w.-]+\/[\w.-]+$/.test(repo)) {
    throw new Error("请通过 --repo <用户名/公开仓库名> 指定开启了 Discussions 的 GitHub 公开仓库");
  }
  const apiUrl = `https://giscus.app/api/discussions/categories?repo=${encodeURIComponent(repo)}`;
  console.log(`正在查询仓库 Discussions 信息: ${repo} ...`);
  const resp = await fetch(apiUrl, {
    headers: { Accept: "application/json", "User-Agent": "obsidian-blog-setup" },
  });
  if (!resp.ok) {
    const detail = await resp.text().catch(() => "");
    throw new Error(
      `查询 Giscus 接口失败 (HTTP ${resp.status}) ${detail}\n` +
        "请确认：\n  1. 该仓库为 Public 公开仓库\n  2. 已在仓库 Settings -> General -> Features 中勾选 Discussions\n  3. 已为该仓库安装 Giscus App (https://github.com/apps/giscus)",
    );
  }
  const data = await resp.json();
  const repoId = data?.repositoryId || "";
  const categories = Array.isArray(data?.categories) ? data.categories : [];
  if (!repoId || !categories.length) {
    throw new Error("未获取到有效的 Discussions 分类，请确认仓库已开启 Discussions 且已安装 Giscus App。");
  }
  const chosen =
    categories.find((c) => String(c?.name || "").toLowerCase() === categoryName.toLowerCase()) ||
    categories.find((c) => ["Announcements", "General"].includes(c?.name)) ||
    categories[0];

  const cfg = loadConfig(configPath);
  cfg.giscus = {
    ...(cfg.giscus || {}),
    enabled: true,
    repo,
    repo_id: repoId,
    category: chosen.name,
    category_id: chosen.id,
    mapping: cfg.giscus?.mapping || "specific",
    theme_light: cfg.giscus?.theme_light || "catppuccin_latte",
    theme_dark: cfg.giscus?.theme_dark || "catppuccin_mocha",
  };
  fs.writeFileSync(configPath, JSON.stringify(cfg, null, 4) + "\n", "utf8");
  console.log(`Giscus 配置已写入 site.config.json:`);
  console.log(`  repo        : ${repo}`);
  console.log(`  repo_id     : ${repoId}`);
  console.log(`  category    : ${chosen.name} (${chosen.id})`);
  if (fs.existsSync(path.join(blogRoot, ".export-cache", "current"))) {
    const reader = createWorktreeGitReader(vaultRoot);
    const headSha = git(vaultRoot, ["rev-parse", "HEAD"], true) || "";
    await buildSite({ outDir, reader, config: cfg, skipExport: true, headSha });
    console.log("已基于本地缓存重新生成静态页面并激活评论组件。");
  }
}

async function cli() {
  const [cmd = "build", ...args] = process.argv.slice(2);
  if (args.includes("--dry-run") && cmd !== "release" && cmd !== "redeploy") throw Error("--dry-run 仅适用于 release");
  const outIdx = args.indexOf("--out");
  const outDir = outIdx >= 0 ? path.resolve(args[outIdx + 1]) : path.join(blogRoot, "dist");
  const baseIdx = args.indexOf("--base");
  const explicitBase = baseIdx >= 0 ? args[baseIdx + 1] : null;
  const skipExport = args.includes("--skip-export");
  const forceFullExport = args.includes("--full") || args.includes("--full-export");

  if (cmd === "setup-giscus") {
    const repoIdx = args.indexOf("--repo");
    const catIdx = args.indexOf("--category");
    await setupGiscus({
      repo: repoIdx >= 0 ? args[repoIdx + 1] : "",
      categoryName: catIdx >= 0 ? args[catIdx + 1] : "Announcements",
      outDir,
    });
    return;
  }
  if (cmd === "metadata") {
    const items = backfillMissingMetadata(vaultRoot);
    for (const item of items) console.log("已补全", item.key, item.date, item.slug);
    console.log("共补全", items.length, "篇。请检查并提交后再发布。");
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
  if (cmd === "release" || cmd === "redeploy") {
    if (skipExport) throw Error("发布不支持跳过原生导出");
    await runRelease({
      outDir,
      dryRun: args.includes("--dry-run"),
      autoYes: args.includes("--yes"),
      explicitBase,
      forceFullExport: forceFullExport || cmd === "redeploy",
    });
    return;
  }
  throw new Error(`未知命令: ${cmd}（支持 doctor | build | preview | check | metadata | setup-giscus | release | redeploy）`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  cli().catch((err) => {
    console.error(`错误: ${err.message}`);
    process.exit(1);
  });
}
