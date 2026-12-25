import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { execFileSync } from "node:child_process";
import { runPatchMatrix } from "../patches/index.mjs";
import {
  createMemoryReader,
  createWorktreeGitReader,
  findUntrackedPublishedNotes,
  backfillMissingMetadata,
} from "../src/content.mjs";
import { analyzeSite, buildSite, loadConfig } from "../src/site.mjs";
import { computeReleaseDiff, formatReleaseReport, runCheck, runRelease } from "../src/build.mjs";
import { createMockObsidianExporter } from "./helpers.mjs";

const TEST_CONFIG = {
  ...loadConfig(),
  site_url: "https://greenhandhand.github.io/markdown-note",
};

test("strict publish === true pre-filter excludes drafts and scrubs unpublished links & metadata.json", async () => {
  const reader = createMemoryReader({
    "00_Inbox/draft-no-flag.md": `---\ntags:\n  - 强化学习\n---\n# 私密草稿内部标题\n\n私密未公开正文，引用 [[published-post]]。`,
    "00_Inbox/explicit-false.md": `---\npublish: false\ndate: 2026-12-23\nslug: hidden-false\n---\n# 显式关闭发布\n\n不应出现。`,
    "00_Inbox/draft-true.md": `---\npublish: true\ndraft: true\ndate: 2026-12-23\nslug: hidden-draft\n---\n# 草稿优先排除\n\n不应出现。`,
    "02_Areas/强化学习/published-post.md": `---\npublish: true\ndate: 2026-12-23\nslug: published-post\n---\n# 正式公开文章\n\n引用未发布笔记 [[draft-no-flag|待整理章节]] 与 [[explicit-false|隐藏笔记]]。`,
  });
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-test-filter-"));
  try {
    const analysis = await buildSite({
      outDir,
      reader,
      config: TEST_CONFIG,
      exportPosts: createMockObsidianExporter({
        "00_inbox/stale-cached-private.html": {
          title: "私密缓存残留",
          sourcePath: "00_Inbox/explicit-false.md",
          exportPath: "00_inbox/stale-cached-private.html",
        },
      }),
      quiet: true,
    });
    assert.equal(analysis.posts.length, 1);
    assert.equal(analysis.posts[0].slug, "published-post");
    for (const checkFile of [
      "assets/posts.js",
      "posts/site-lib/metadata.json",
      "rss.xml",
      "posts/02_areas/强化学习/published-post.html",
    ]) {
      const txt = fs.readFileSync(path.join(outDir, checkFile), "utf8");
      assert.ok(!txt.includes("私密草稿内部标题"), `${checkFile} leaked private title`);
      assert.ok(!txt.includes("私密缓存残留"), `${checkFile} leaked stale cache`);
      assert.ok(!txt.includes("draft-no-flag"), `${checkFile} leaked draft-no-flag`);
      assert.ok(!txt.includes("explicit-false"), `${checkFile} leaked explicit-false`);
      assert.ok(!txt.includes("hidden-false"), `${checkFile} leaked hidden-false`);
      assert.ok(!txt.includes("hidden-draft"), `${checkFile} leaked hidden-draft`);
    }
    const rss = fs.readFileSync(path.join(outDir, "rss.xml"), "utf8");
    assert.ok(rss.includes("https://greenhandhand.github.io/markdown-note/posts/published-post.html"));
    // Stable permalink redirect stub exists at posts/published-post.html
    assert.ok(fs.existsSync(path.join(outDir, "posts/published-post.html")));
    const articleHtml = fs.readFileSync(
      path.join(outDir, "posts/02_areas/强化学习/published-post.html"),
      "utf8",
    );
    assert.equal(articleHtml.match(/href="\.\.\/unpublished\.html"/g)?.length, 2);
    assert.ok(articleHtml.includes("待整理章节"));
    assert.ok(articleHtml.includes("隐藏笔记"));
    assert.equal(analysis.unselectedLinks.length, 2);
  } finally {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});

test("auto-summary skips opening fenced code blocks and preserves comment markers inside code", async () => {
  const reader = createMemoryReader({
    "02_Areas/编程/code-first.md": [
      "---",
      "publish: true",
      "date: 2026-12-23",
      "slug: code-first",
      "---",
      "# 代码开头的文章",
      "",
      "```text",
      "import torch",
      "[^1]: 这是一个脚注语法示例",
      "%% 这里的双百分号不应被当作注释删除 %%",
      "```",
      "",
      "这是正文真正的第一段导读文字，包含一个真实脚注引用[^real]。",
      "",
      "[^real]: 这是文末真正的脚注内容，支持行内公式 $x + 1$。",
    ].join("\n"),
  });
  const analysis = await analyzeSite({ reader, config: TEST_CONFIG });
  const note = analysis.notes[0];
  assert.ok(note.post.summary.startsWith("这是正文真正的第一段导读文字"));
  assert.ok(!note.post.summary.includes("import torch"));
  assert.ok(note.rawBody.includes("[^1]: 这是一个脚注语法示例"));
  assert.ok(note.rawBody.includes("%% 这里的双百分号不应被当作注释删除 %%"));
  assert.deepEqual(analysis.brokenRefs, []);
});

test("stable slug avoids false add/remove diff when moving directories and emits historical redirect", async () => {
  const noteMarkdown = `---\npublish: true\ndate: 2026-12-23\nslug: reinforce\ncategory: 强化学习\n---\n# REINFORCE 算法\n\n策略梯度导读。`;
  const before = await analyzeSite({
    reader: createMemoryReader({ "00_Inbox/强化学习/REINFORCE算法.md": noteMarkdown }),
    config: TEST_CONFIG,
  });
  const afterReader = createMemoryReader({ "02_Areas/强化学习/REINFORCE算法.md": noteMarkdown });
  const after = await analyzeSite({
    reader: afterReader,
    config: TEST_CONFIG,
  });
  assert.equal(before.posts[0].permalink, "posts/reinforce.html");
  assert.equal(after.posts[0].permalink, "posts/reinforce.html");
  const diff = computeReleaseDiff(after, before);
  assert.equal(diff.added.length, 0);
  assert.equal(diff.removed.length, 0);
  assert.equal(diff.updated.length, 0);

  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-test-moved-"));
  try {
    await buildSite({
      outDir,
      reader: afterReader,
      config: TEST_CONFIG,
      previousManifest: {
        notes: [{ slug: "reinforce", exportUrl: "posts/00_inbox/强化学习/reinforce算法.html" }],
      },
      exportPosts: createMockObsidianExporter(),
      quiet: true,
    });
    assert.ok(fs.existsSync(path.join(outDir, "posts/reinforce.html")));
    assert.ok(fs.existsSync(path.join(outDir, "posts/00_inbox/强化学习/reinforce算法.html")));
    assert.ok(fs.existsSync(path.join(outDir, "posts/02_areas/强化学习/reinforce算法.html")));
  } finally {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});

test("Excalidraw SVG/MD resolves from git-tracked files while untracked assets report diagnostics", async () => {
  const svgContent = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>`;
  const reader = createMemoryReader(
    {
      "02_Areas/计算机组成原理/cpu.md": `---
publish: true
date: 2026-12-23
slug: cpu
---
# 中央处理器
![[97_Excalidraw/cpu-bus.excalidraw|CPU 单总线|800|center]]
![[untracked-diagram.png]]
`,
      "97_Excalidraw/cpu-bus.excalidraw.svg": svgContent,
    },
    {
      "98_Assets/untracked-diagram.png": Buffer.from([0x89, 0x50, 0x4e, 0x47]),
    },
  );
  const analysis = await analyzeSite({ reader, config: TEST_CONFIG });
  assert.equal(analysis.referencedAssets.size, 1);
  assert.equal(analysis.brokenRefs.length, 1);
  assert.match(analysis.brokenRefs[0], /附件尚未加入 Git 跟踪 · 98_Assets\/untracked-diagram\.png/);
});

test("Webpage HTML Export post-processor repairs equation \\ref inline, injects ^blockId, and merges MathJax CSS", async () => {
  const reader = createMemoryReader({
    "00_Inbox/强化学习/rl.md": [
      "---",
      "publish: true",
      "date: 2026-12-23",
      "slug: rl-test",
      "---",
      "# 强化学习测试",
      "",
      "$$",
      "J(\\theta) = \\mathbb{E}_{\\tau}[R(\\tau)] \\tag{1}",
      "$$",
      "",
      "由式 $\\ref{eq:1}$ 可得结论。",
      "",
      "> [!Question]- 折叠推导",
      "> 这里是折叠块内部推导。",
      "",
      "^acb1a5",
      "",
      "回顾 [[#^acb1a5|折叠推导]]：",
    ].join("\n"),
  });
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-test-postproc-"));
  try {
    const res = await buildSite({
      outDir,
      reader,
      config: TEST_CONFIG,
      exportPosts: createMockObsidianExporter(),
      quiet: true,
    });
    assert.deepEqual(res.brokenRefs, []);
    const html = fs.readFileSync(path.join(outDir, "posts/00_inbox/强化学习/rl.html"), "utf8");
    // Equation block got id="mjx-eqn-1" and paragraph stayed unbroken inline
    assert.ok(html.includes('id="mjx-eqn-1"'));
    assert.match(
      html,
      /<p>由式 <a class="blog-eq-ref" href="00_inbox\/强化学习\/rl\.html#mjx-eqn-1" data-eq-target="mjx-eqn-1">\(1\)<\/a> 可得结论。<\/p>/,
    );
    assert.ok(!html.includes("em-math-citation-container"));
    // Callout got id="^acb1a5" and same-page link adapted to <base href="../..">
    assert.match(html, /<div class="callout is-collapsible"[^>]*id="\^acb1a5">/);
    assert.ok(html.includes('href="00_inbox/强化学习/rl.html#^acb1a5"'));
    // Unified MathJax CSS stripped app:// font-face and retained mjx-c glyph rules
    const mjxCss = fs.readFileSync(
      path.join(outDir, "posts/site-lib/styles/mathjax-complete.css"),
      "utf8",
    );
    assert.ok(mjxCss.includes("mjx-c.mjx-c1D44E"));
    assert.ok(!mjxCss.includes("app://"));
  } finally {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});

test("upstream patch verification enforces all 4 rows of Codex staleness matrix", () => {
  let state = { buggy: true };
  const applied = runPatchMatrix(
    [
      {
        name: "demo-valid-patch",
        upstream: "https://github.com/example/lib/issues/1",
        affectedVersions: "1.0.0",
        reproduce: (ctx) => ctx.buggy === true,
        apply: (ctx) => {
          ctx.buggy = false;
        },
        verify: (ctx) => ctx.buggy === false,
      },
    ],
    state,
  );
  assert.equal(applied.length, 1);
  assert.throws(
    () =>
      runPatchMatrix([
        {
          name: "obsolete-patch",
          upstream: "https://github.com/example/lib/issues/2",
          affectedVersions: "1.0.0",
          reproduce: () => false,
          apply: () => {},
          verify: () => true,
        },
      ]),
    /上游已修复该问题，无需继续保留临时补丁/,
  );
  assert.throws(
    () =>
      runPatchMatrix([
        {
          name: "ineffective-patch",
          upstream: "https://github.com/example/lib/issues/3",
          affectedVersions: "1.0.0",
          reproduce: () => true,
          apply: () => {},
          verify: () => false,
        },
      ]),
    /补丁应用后仍未修复问题/,
  );
  assert.throws(
    () =>
      runPatchMatrix([
        {
          name: "throwing-patch",
          upstream: "https://github.com/example/lib/issues/4",
          affectedVersions: "1.0.0",
          reproduce: () => {
            throw new Error("unexpected internal API change");
          },
          apply: () => {},
          verify: () => true,
        },
      ]),
    /出现未知行为，请重新验证/,
  );
});

test("git release check & single-commit gh-pages deploy compute exact diffs with zero HTML history bloat", async (t) => {
  const previous = process.env.BLOG_PAGES_REMOTE;
  process.env.BLOG_PAGES_REMOTE = "origin";
  t.after(() => {
    if (previous === undefined) delete process.env.BLOG_PAGES_REMOTE;
    else process.env.BLOG_PAGES_REMOTE = previous;
  });
  const rootTmp = fs.mkdtempSync(path.join(os.tmpdir(), "blog-git-workflow-"));
  const remoteDir = path.join(rootTmp, "origin.git");
  const repoDir = path.join(rootTmp, "vault");
  const outDir = path.join(rootTmp, "dist");
  fs.mkdirSync(remoteDir, { recursive: true });
  fs.mkdirSync(repoDir, { recursive: true });
  execFileSync("git", ["-C", remoteDir, "init", "--bare"]);
  const git = (...args) => execFileSync("git", ["-C", repoDir, ...args], { encoding: "utf8" });

  try {
    git("init", "-b", "master");
    git("config", "user.email", "test@example.com");
    git("config", "user.name", "Tester");
    git("remote", "add", "origin", remoteDir);
    fs.mkdirSync(path.join(repoDir, "00_Inbox"), { recursive: true });
    fs.mkdirSync(path.join(repoDir, "98_Assets"), { recursive: true });
    fs.writeFileSync(
      path.join(repoDir, "00_Inbox/keep-and-update.md"),
      `---\npublish: true\ndate: 2026-12-20\nslug: actor-critic\n---\n# Actor-Critic 算法\n\n第一版正文。\n![[pic.svg]]\n`,
    );
    fs.writeFileSync(
      path.join(repoDir, "00_Inbox/to-unpublish.md"),
      `---\npublish: true\ndate: 2026-12-19\nslug: old-post\n---\n# 旧文章\n\n即将撤下。\n`,
    );
    fs.writeFileSync(
      path.join(repoDir, "98_Assets/pic.svg"),
      `<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>`,
    );
    git("add", "-A");
    git("commit", "-m", "initial blog state");

    // First release: deploys orphan single-commit gh-pages
    const firstRel = await runRelease({
      repoDir,
      outDir,
      config: TEST_CONFIG,
      patchesDir: "/nonexistent",
      autoYes: true,
      exportPosts: createMockObsidianExporter(),
    });
    assert.equal(firstRel.pushed, true);
    assert.equal(
      execFileSync("git", ["-C", remoteDir, "rev-list", "--count", "gh-pages"], {
        encoding: "utf8",
      }).trim(),
      "1",
    );

    // Modify existing post + asset, unpublish old-post, and create a new post missing date/slug
    fs.writeFileSync(
      path.join(repoDir, "00_Inbox/keep-and-update.md"),
      `---\npublish: true\ndate: 2026-12-20\nslug: actor-critic\n---\n# Actor-Critic 算法\n\n第二版正文，带失效锚点 [[#不存在的章节]]。\n![[pic.svg]]\n`,
    );
    fs.writeFileSync(
      path.join(repoDir, "98_Assets/pic.svg"),
      `<svg xmlns="http://www.w3.org/2000/svg"><rect width="5" height="5"/></svg>`,
    );
    fs.writeFileSync(
      path.join(repoDir, "00_Inbox/to-unpublish.md"),
      `---\npublish: false\ndate: 2026-12-19\nslug: old-post\n---\n# 旧文章\n\n已撤下。\n`,
    );
    fs.writeFileSync(
      path.join(repoDir, "00_Inbox/GAE.md"),
      `---\npublish: true\n---\n# GAE 算法\n\n广义优势估计正文。\n`,
    );

    const filled = backfillMissingMetadata(repoDir, "2026-12-24");
    assert.equal(filled.length, 1);
    assert.equal(filled[0].date, "2026-12-24");
    assert.equal(filled[0].slug, "gae");

    const untrackedBeforeAdd = findUntrackedPublishedNotes(createWorktreeGitReader(repoDir));
    assert.deepEqual(untrackedBeforeAdd, ["00_Inbox/GAE.md"]);

    // Dirty worktree blocks non-dry-run release
    await assert.rejects(
      () => runRelease({ repoDir, outDir, config: TEST_CONFIG, patchesDir: "/nonexistent" }),
      /检测到工作区有尚未提交的修改/,
    );

    git("add", "-A");
    git("commit", "-m", "publish GAE and update Actor-Critic");
    const check = await runCheck({
      repoDir,
      config: TEST_CONFIG,
      patchesDir: "/nonexistent",
      useHead: true,
    });
    assert.deepEqual(
      check.diff.added.map((x) => x.title),
      ["GAE 算法"],
    );
    assert.deepEqual(
      check.diff.updated.map((x) => x.title),
      ["Actor-Critic 算法"],
    );
    assert.deepEqual(
      check.diff.removed.map((x) => x.title),
      ["旧文章"],
    );
    assert.equal(check.diff.changedAssets.length, 1);
    assert.equal(check.diff.brokenRefs.length, 1);
    const reportText = formatReleaseReport(check.diff, {
      baselineRef: check.baselineInfo.ref,
      baselineSha: check.baselineInfo.sha,
    });
    assert.match(reportText, /新增 1 篇\n  \+ GAE 算法/);
    assert.match(reportText, /更新 1 篇\n  ~ Actor-Critic 算法/);
    assert.match(reportText, /撤下 1 篇\n  - 旧文章/);
    assert.match(reportText, /附件变更 1 个/);
    assert.match(reportText, /失效引用 1 处/);

    // Second release: gh-pages STILL has exactly 1 commit (zero HTML bloat!) and no vault branch was uploaded.
    await runRelease({
      repoDir,
      outDir,
      config: TEST_CONFIG,
      patchesDir: "/nonexistent",
      autoYes: true,
      exportPosts: createMockObsidianExporter(),
    });
    assert.equal(
      execFileSync("git", ["-C", remoteDir, "rev-list", "--count", "gh-pages"], {
        encoding: "utf8",
      }).trim(),
      "1",
    );
    const remote = (...args) => execFileSync("git", ["-C", remoteDir, ...args], { encoding: "utf8" });
    assert.equal(remote("branch", "--format=%(refname:short)").trim(), "gh-pages");
    const tree = remote("ls-tree", "-r", "--name-only", "gh-pages");
    assert.match(tree, /^\.nojekyll$/m);
    assert.doesNotMatch(tree, /\.blog-output|\.md$/m);
    assert.equal(remote("log", "-1", "--format=%ae", "gh-pages").trim(), "blog@localhost");
  } finally {
    fs.rmSync(rootTmp, { recursive: true, force: true });
  }
});
