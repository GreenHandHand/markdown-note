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
  loadPublishedNotes,
  findUntrackedPublishedNotes,
  backfillMissingMetadata,
} from "../src/content.mjs";
import { analyzeSite, buildSite, loadConfig } from "../src/site.mjs";
import { computeReleaseDiff, formatReleaseReport, runCheck, runRelease } from "../src/build.mjs";
const TEST_CONFIG = {
  ...loadConfig(),
  site_url: "https://greenhandhand.github.io/markdown-note",
};
test("strict publish === true pre-filter excludes drafts and omitted publish from all outputs", async () => {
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
    });
    assert.equal(analysis.posts.length, 1);
    assert.equal(analysis.posts[0].slug, "published-post");
    const postsJs = fs.readFileSync(path.join(outDir, "assets/posts.js"), "utf8");
    assert.ok(!postsJs.includes("私密草稿内部标题"));
    assert.ok(!postsJs.includes("私密未公开正文"));
    assert.ok(!postsJs.includes("draft-no-flag"));
    assert.ok(!postsJs.includes("hidden-false"));
    assert.ok(!postsJs.includes("hidden-draft"));
    const rss = fs.readFileSync(path.join(outDir, "rss.xml"), "utf8");
    assert.ok(rss.includes("https://greenhandhand.github.io/markdown-note/posts/published-post.html"));
    assert.ok(!rss.includes("hidden-false"));
    const articleHtml = fs.readFileSync(path.join(outDir, "posts/published-post.html"), "utf8");
    // Pending articles share a landing page and never appear in related posts.
    assert.equal(articleHtml.match(/href="\.\.\/unpublished\.html"/g)?.length, 2);
    assert.ok(articleHtml.includes("待整理章节"));
    assert.ok(articleHtml.includes("隐藏笔记"));
    assert.ok(!articleHtml.includes("关联笔记"));
    assert.equal(analysis.unselectedLinks.length, 2);
  } finally {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});
test("token-based footnotes and auto-summary never corrupt or extract fenced code blocks", async () => {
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
  // Summary skipped the opening code fence completely
  assert.ok(note.post.summary.startsWith("这是正文真正的第一段导读文字"));
  assert.ok(!note.post.summary.includes("import torch"));
  // Code block preserved `[^1]: 这是一个脚注语法示例` and `%% ... %%` verbatim
  assert.ok(note.html.includes("[^1]: 这是一个脚注语法示例"));
  assert.ok(note.html.includes("%% 这里的双百分号不应被当作注释删除 %%"));
  assert.ok(!note.html.includes('id="^fn-1"'));
  // Real footnote rendered properly
  assert.ok(note.html.includes('href="#%5Efn-real"'));
  assert.ok(note.html.includes('id="^fn-real"'));
});
test("stable slug preserves article URL and avoids false add/remove diff when moving directories", async () => {
  const noteMarkdown = `---\npublish: true\ndate: 2026-12-23\nslug: reinforce\ncategory: 强化学习\n---\n# REINFORCE 算法\n\n策略梯度导读。`;
  const before = await analyzeSite({
    reader: createMemoryReader({ "00_Inbox/强化学习/REINFORCE算法.md": noteMarkdown }),
    config: TEST_CONFIG,
  });
  const after = await analyzeSite({
    reader: createMemoryReader({ "02_Areas/强化学习/REINFORCE算法.md": noteMarkdown }),
    config: TEST_CONFIG,
  });
  assert.equal(before.posts[0].url, "posts/reinforce.html");
  assert.equal(after.posts[0].url, "posts/reinforce.html");
  const diff = computeReleaseDiff(after, before);
  assert.equal(diff.added.length, 0);
  assert.equal(diff.removed.length, 0);
  assert.equal(diff.updated.length, 0);
});
test("Excalidraw exported SVG resolves from git-tracked files while untracked assets report diagnostics", async () => {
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
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-test-assets-"));
  try {
    const analysis = await buildSite({ outDir, reader, config: TEST_CONFIG });
    const html = analysis.notes[0].html;
    assert.match(html, /<img loading="lazy" src="\.\.\/assets\/media\/[0-9a-f]{16}\.svg" alt="CPU 单总线">/);
    assert.equal(analysis.referencedAssets.size, 1);
    assert.equal(analysis.brokenRefs.length, 1);
    assert.match(analysis.brokenRefs[0], /附件尚未加入 Git 跟踪 · 98_Assets\/untracked-diagram\.png/);
  } finally {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});
test("KaTeX display align, inline align, equation refs, pseudocode, and callout block IDs render cleanly", async () => {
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
      "\\begin{align}",
      "J(\\theta) &= \\mathbb{E}_{\\tau}[R(\\tau)] \\tag{1}",
      "\\end{align}",
      "$$",
      "",
      "由式 $\\ref{eq:1}$ 以及行内对齐 $\\begin{align} a &= 1 \\\\ b &= 2 \\end{align}$ 可得结论。",
      "",
      "> [!Question]- 折叠推导",
      "> 这里是折叠块内部推导。",
      "",
      "^acb1a5",
      "",
      "回顾 [[#^acb1a5|折叠推导]]：",
      "",
      "```pseudo",
      "\\begin{algorithm}",
      "\\caption{One-step TD}",
      "\\begin{algorithmic}",
      "\\Input 学习率 $\\alpha$",
      "\\While{未收敛}",
      "    \\State $V(s) \\leftarrow V(s) + \\alpha \\delta$",
      "\\EndWhile",
      "\\Return $V$",
      "\\end{algorithmic}",
      "\\end{algorithm}",
      "```",
    ].join("\n"),
  });
  const analysis = await analyzeSite({ reader, config: TEST_CONFIG });
  assert.deepEqual(analysis.brokenRefs, []);
  const html = analysis.notes[0].html;
  // Display align uses {align*} so lines never auto-number unless explicit \tag{...} is present
  assert.ok(html.includes("\\begin{align*}"));
  assert.ok(!html.includes('class="eqn-num"'));
  assert.ok(html.includes('id="eq-1"'));
  assert.ok(html.includes('<a class="eq-ref" href="#eq-1">(1)</a>'));
  // Standalone ^acb1a5 attached directly onto <details class="callout" ... id="^acb1a5">
  assert.match(html, /<details class="callout" data-callout="question" id="\^acb1a5">/);
  assert.ok(!html.includes('<p id="^acb1a5">'));
  // Pseudocode block rendered as academic algorithm figure
  assert.ok(html.includes('<figure class="algorithm">'));
  assert.ok(html.includes("One-step TD"));
});
test("upstream patch verification enforces all 4 rows of Codex staleness matrix", () => {
  // 1. Upstream has bug, patch fixes it -> allow build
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
  // 2. Upstream already fixed -> reject build and demand patch removal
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
  // 3. Bug exists, patch still fails verification -> reject build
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
  // 4. Unknown exception or non-boolean -> reject build and ask to re-verify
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
test("git release check computes add/update/remove/asset diffs and blocks dirty or diverged state", async () => {
  const repoDir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-git-workflow-"));
  const git = (...args) => execFileSync("git", ["-C", repoDir, ...args], { encoding: "utf8" });
  try {
    git("init", "-b", "master");
    git("config", "user.email", "test@example.com");
    git("config", "user.name", "Tester");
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
    git("branch", "blog");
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
    // Backfill fills missing date & slug once
    const filled = backfillMissingMetadata(repoDir, "2026-12-24");
    assert.equal(filled.length, 1);
    assert.equal(filled[0].date, "2026-12-24");
    assert.equal(filled[0].slug, "gae");
    // Untracked publish:true note is caught before git add
    const untrackedBeforeAdd = findUntrackedPublishedNotes(createWorktreeGitReader(repoDir));
    assert.deepEqual(untrackedBeforeAdd, ["00_Inbox/GAE.md"]);
    // Dirty worktree blocks non-dry-run release
    await assert.rejects(
      () => runRelease({ repoDir, config: TEST_CONFIG, patchesDir: "/nonexistent" }),
      /检测到工作区有尚未提交的修改/,
    );
    // Commit changes to master and verify release diff report against blog branch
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
      baselineRef: "blog",
      baselineSha: check.baselineInfo.sha,
    });
    assert.match(reportText, /新增 1 篇\n  \+ GAE 算法/);
    assert.match(reportText, /更新 1 篇\n  ~ Actor-Critic 算法/);
    assert.match(reportText, /撤下 1 篇\n  - 旧文章/);
    assert.match(reportText, /附件变更 1 个/);
    assert.match(reportText, /失效引用 1 处/);
    // Simulate an illegal merge/commit directly on blog branch -> fast-forward check must block
    git("checkout", "blog");
    fs.writeFileSync(path.join(repoDir, "00_Inbox/hotfix.md"), "# hotfix\n");
    git("add", "-A");
    git("commit", "-m", "direct commit on blog");
    git("checkout", "master");
    await assert.rejects(
      () => runRelease({ repoDir, config: TEST_CONFIG, patchesDir: "/nonexistent" }),
      /无法快进更新/,
    );
  } finally {
    fs.rmSync(repoDir, { recursive: true, force: true });
  }
});
