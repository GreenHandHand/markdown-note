import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { createMemoryReader, backfillMissingMetadata, parseFrontmatter } from "../src/content.mjs";
import { analyzeSite, buildSite, loadConfig, vaultRoot, blogRoot } from "../src/site.mjs";
import { runRelease, runCheck, computeReleaseDiff } from "../src/build.mjs";
import { outputPath } from "../src/output.mjs";
import { validatePages } from "../src/validate.mjs";
import { compareTopicPosts } from "../web/matching.js";
import { createMockObsidianExporter } from "./helpers.mjs";

function temporary(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-regression-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}
function repo(t) {
  const dir = temporary(t);
  const git = (...args) => execFileSync("git", ["-C", dir, ...args], { stdio: "pipe" });
  git("init", "-b", "master");
  git("config", "user.email", "test@example.org");
  git("config", "user.name", "Test");
  return { dir, git };
}
const article = (body, meta = "") =>
  "---\npublish: true\ndate: 2026-12-20\nslug: post\ncategory: Test\n" + meta + "---\n" + body;
const data = (body, meta) => createMemoryReader({ "notes/demo.md": article(body, meta) });
const analyze = (body, meta) => analyzeSite({ reader: data(body, meta) });
const mockBuild = (opts) =>
  buildSite({ exportPosts: createMockObsidianExporter(), quiet: true, ...opts });

test("protect source directories, unrelated files and changes to an old build", async (t) => {
  const dir = temporary(t);
  for (const dest of [vaultRoot, blogRoot, path.join(blogRoot, "src"), path.dirname(vaultRoot)]) {
    assert.throws(() => outputPath(dest), /拒绝/);
  }
  fs.writeFileSync(path.join(dir, "notes.md"), "important");
  const reader = data("内容");
  await assert.rejects(mockBuild({ outDir: dir, reader }), /拒绝/);
  assert.equal(fs.readFileSync(path.join(dir, "notes.md"), "utf8"), "important");

  const outDir = path.join(dir, "preview");
  await mockBuild({ outDir, reader });
  await mockBuild({ outDir, reader });
  fs.writeFileSync(path.join(outDir, ".DS_Store"), "finder-metadata");
  await mockBuild({ outDir, reader });
  fs.writeFileSync(path.join(outDir, "extra.md"), "important");
  await assert.rejects(mockBuild({ outDir, reader }), /拒绝/);
  const alias = path.join(dir, "alias");
  fs.symlinkSync(outDir, alias, "dir");
  assert.throws(() => outputPath(alias), /拒绝/);
});

test("dry run never edits missing fields, metadata fills blanks once and preserves CRLF", async (t) => {
  const { dir: repoDir, git } = repo(t);
  const file = path.join(repoDir, "demo.md");
  const before = "---\r\npublish: true\r\ndate: # publish date\r\nslug: ''\r\n---\r\n# Demo\r\n";
  fs.writeFileSync(file, before);
  git("add", "demo.md");
  git("commit", "-m", "test");
  await assert.rejects(runRelease({ repoDir, dryRun: true }), /metadata/);
  assert.equal(fs.readFileSync(file, "utf8"), before);
  assert.equal(backfillMissingMetadata(repoDir, "2026-12-24").length, 1);
  const result = fs.readFileSync(file, "utf8");
  assert.equal(parseFrontmatter(result, file).meta.slug, "demo");
  assert.match(result, /date: 2026-12-24 # publish date\r\n/);
  assert.doesNotMatch(result, /(?<!\r)\n/);
  assert.equal(backfillMissingMetadata(repoDir).length, 0);
});

test("a website-only change or changed public metadata triggers a release diff", async (t) => {
  const { dir: repoDir, git } = repo(t);
  fs.mkdirSync(path.join(repoDir, ".blog"));
  const css = path.join(repoDir, ".blog", "theme.css");
  fs.writeFileSync(css, "body{}");
  fs.writeFileSync(path.join(repoDir, "demo.md"), article("正文"));
  git("add", "-A");
  git("commit", "-m", "initial");
  git("branch", "blog");
  assert.equal((await runCheck({ repoDir, explicitBase: "blog" })).diff.siteChanged, false);
  fs.writeFileSync(css, "body{margin:0}");
  assert.equal((await runCheck({ repoDir, explicitBase: "blog" })).diff.siteChanged, true);
  git("commit", "-am", "style only");
  const check = await runCheck({ repoDir, explicitBase: "blog", useHead: true });
  assert.equal(check.diff.siteChanged, true);
  assert.equal(check.diff.updated.length, 0);

  const original = await analyze("正文");
  const after = await analyzeSite({
    reader: data("正文"),
    config: { ...loadConfig(), bio: "changed" },
  });
  assert.equal(computeReleaseDiff(after, original).siteChanged, true);
  for (const field of ["tags: [other]", "comments: false", "pinned_rank: 2", "order: 1"]) {
    assert.equal(computeReleaseDiff(await analyze("正文", field + "\n"), original).updated.length, 1);
  }
});

test("private files and bare wiki targets stay out of HTML, metadata.json, RSS, and search", async (t) => {
  const reader = createMemoryReader({
    "hidden-name.md": "---\npublish: false\ncomments: invalid\n---\n私人内容",
    "bad.md": "---\ninvalid: [\n---\n私人内容",
    "demo.md": article(
      "请看未收录的 [[hidden-name]] 和 [[hidden-name|公开别名]]，以及 [[00_Inbox/机器学习/线性模型#最小二乘法]]。",
    ),
  });
  const outDir = temporary(t);
  const x = await mockBuild({ reader, outDir });
  assert.equal(x.posts.length, 1);
  assert.ok(x.warnings.some((w) => w.includes("未公开双链")));
  assert.ok(x.warnings.some((w) => w.includes("bad.md")));
  for (const file of [
    "assets/posts.js",
    "posts/demo.html",
    "posts/site-lib/metadata.json",
    "rss.xml",
  ]) {
    const text = fs.readFileSync(path.join(outDir, file), "utf8");
    assert.doesNotMatch(text, /hidden-name|私人内容|00_Inbox\/机器学习\/线性模型/);
  }
  const articleHtml = fs.readFileSync(path.join(outDir, "posts/demo.html"), "utf8");
  assert.match(articleHtml, /公开别名/);
  assert.match(articleHtml, /最小二乘法/);
});

test("a closer untracked attachment or ambiguous images report brokenRefs cleanly", async () => {
  const reader = createMemoryReader(
    {
      "notes/demo.md": article("![[figure.png]]\n\n![[pic.png]]"),
      "98_Assets/figure.png": "old",
      "98_Assets/pic.png": "one",
      "97_Excalidraw/pic.png": "two",
    },
    { "notes/figure.png": "new" },
  );
  const x = await analyzeSite({ reader });
  assert.ok(x.brokenRefs.some((m) => m.includes("notes/figure.png")));
  assert.ok(x.brokenRefs.some((m) => m.includes("同名附件")));
  assert.equal(x.referencedAssets.size, 0);
});

test("output validation honors <base href> and catches duplicate IDs, dangling anchors, and missing assets", () => {
  const badPages = new Map([
    ["index.html", '<a href="next.html#gone">go</a><img src="missing.png">'],
    ["next.html", '<p id="x"></p><p id="x"></p>'],
  ]);
  assert.equal(validatePages(badPages, () => false).length, 3);

  // Nested Webpage HTML Export page with <base href="../.."> resolves ../index.html & site-lib/* against posts/
  const exportedPages = new Map([
    ["index.html", '<div id="archive"></div>'],
    [
      "posts/02_areas/math/matrix.html",
      '<head><base href="../.."><link rel="stylesheet" href="site-lib/styles/app.css"></head>' +
        '<body><a href="../index.html#archive">Home</a><a href="#fn-1">[1]</a><li id="fn-1">note</li></body>',
    ],
  ]);
  assert.deepEqual(
    validatePages(exportedPages, (f) => f === "posts/site-lib/styles/app.css"),
    [],
  );
});

test("summaries skip leading fragments & inline footnotes; topic order overrides dates", async () => {
  const x = await analyze(
    "从定义可以得到\n\n这是可以独立阅读的文章摘要^[内联脚注中含 [[private-secret]] 与 $a+b$]，解释公式出现的原因和使用场景。",
  );
  assert.match(x.posts[0].summary, /^这是可以独立阅读的文章摘要，解释公式/);
  assert.doesNotMatch(x.posts[0].summary, /private-secret|内联脚注/);
  const list = [
    { title: "AC", date: "2026-01-01", order: 2 },
    { title: "REINFORCE", date: "2026-01-02", order: 1 },
  ];
  assert.equal(list.sort(compareTopicPosts)[0].title, "REINFORCE");
});

test("reading-page prev/next links stay within the same category ordered by topic_order and frontmatter order", async (t) => {
  const outDir = temporary(t);
  const config = {
    ...loadConfig(),
    topic_order: {
      强化学习: ["马尔科夫决策过程", "REINFORCE 算法", "Actor-Critic 算法"],
    },
  };
  const reader = createMemoryReader({
    "rl/ac.md": "---\npublish: true\ndate: 2026-12-23\nslug: ac\ncategory: 强化学习\n---\n# Actor-Critic 算法\n\n正文",
    "rl/reinforce.md": "---\npublish: true\ndate: 2026-12-22\nslug: reinforce\ncategory: 强化学习\n---\n# REINFORCE 算法\n\n正文",
    "rl/mdp.md": "---\npublish: true\ndate: 2026-12-25\nslug: mdp\ncategory: 强化学习\n---\n# 马尔科夫决策过程\n\n正文",
    "rl/intro.md": "---\npublish: true\ndate: 2026-12-24\nslug: intro\ncategory: 强化学习\norder: 0\n---\n# 强化学习引论\n\n正文",
    "agent/skills.md": "---\npublish: true\ndate: 2026-12-23\nslug: skills\ncategory: Agent\n---\n# Agent Skills 简介\n\n正文",
  });
  await mockBuild({ outDir, reader, config });
  const read = (f) => fs.readFileSync(path.join(outDir, f), "utf8");
  // Frontmatter order: 0 places 强化学习引论 before topic_order[0] (1 -> 马尔科夫决策过程 -> 2 -> REINFORCE -> 3 -> AC)
  const mdpHtml = read("posts/rl/mdp.html");
  assert.match(mdpHtml, /← 上一篇[\s\S]*强化学习引论/);
  assert.match(mdpHtml, /下一篇 →[\s\S]*REINFORCE 算法/);
  const reinforceHtml = read("posts/rl/reinforce.html");
  assert.match(reinforceHtml, /← 上一篇[\s\S]*马尔科夫决策过程/);
  assert.match(reinforceHtml, /下一篇 →[\s\S]*Actor-Critic 算法/);
  assert.doesNotMatch(reinforceHtml, /Agent Skills 简介/);
  // Single-post topic omits .blog-prev-next entirely
  const agentHtml = read("posts/agent/skills.html");
  assert.doesNotMatch(agentHtml, /class="blog-prev-next"/);
});

test("Giscus comments inject when configured, and missing eqref or UTF-8 BOM publish typos behave safely", async (t) => {
  const outDir = temporary(t);
  const reader = data("参见未定义公式 $\\ref{eq:99}$。\n\n[^dup]: 第一处\n\n[^dup]: 第二处");
  const config = {
    ...loadConfig(),
    giscus: {
      enabled: true,
      repo: "test/example",
      repo_id: "r",
      category_id: "c",
      category: "FAQ",
      mapping: "specific",
      strict: "1",
      reactions_enabled: "0",
      input_position: "bottom",
      lang: "en",
      theme_light: "day",
      theme_dark: "night",
    },
  };
  const built = await mockBuild({ outDir, reader, config });
  assert.ok(built.brokenRefs.some((msg) => msg.includes("缺失公式编号 · mjx-eqn-99")));
  assert.ok(built.brokenRefs.some((msg) => msg.includes("重复脚注定义 · dup")));
  const html = fs.readFileSync(path.join(outDir, "posts/notes/demo.html"), "utf8");
  assert.ok(html.includes('id="blog-comments"'));
  assert.ok(html.includes('data-repo="test/example"'));
  assert.ok(html.includes('data-theme-dark="night"'));

  await assert.rejects(
    analyzeSite({
      reader: createMemoryReader({ "bom.md": "\uFEFF---\npublish: true\nbad: [\n---\n正文" }),
    }),
    /YAML|bad|can not|unexpected/i,
  );
  await assert.rejects(
    analyzeSite({
      reader: createMemoryReader({
        "str.md": "---\npublish: 'true'\ndate: 2026-12-20\nslug: s\n---\n正文",
      }),
    }),
    /publish 属性需要布尔值/,
  );
});

test("unpublished notices and missing URLs have separate pages under the Pages project path", async (t) => {
  const outDir = temporary(t);
  const config = { ...loadConfig(), site_url: "https://example.org/notes/" };
  await mockBuild({ reader: data("正文"), config, outDir });
  const draft = fs.readFileSync(path.join(outDir, "unpublished.html"), "utf8");
  const missing = fs.readFileSync(path.join(outDir, "404.html"), "utf8");
  assert.ok(draft.includes("404?・ࡇ・") && draft.includes("你没有点错链接，我还没写完 XD"));
  assert.ok(draft.includes("← 返回原文"));
  assert.ok(missing.includes("404!") && missing.includes("这次是真的没找到。"));
  assert.ok(missing.includes('href="/notes/index.html">← 返回首页'));
  assert.ok(missing.includes('href="/notes/assets/theme.css"'));
  assert.doesNotMatch(missing, /返回原文|document\.referrer/);
});

test("unpublished links keep safe labels and resolve to the actual exported article & heading once published", async (t) => {
  const outDir = temporary(t);
  const source = article(
    [
      "[[private/draft#Details|介绍]]，[[private/draft]] 和 [后续](private/draft.md#Details)。",
      "",
      "## Local Section",
      "",
      "[[#Local Section]]",
    ].join("\n"),
  );
  const build = (published) =>
    mockBuild({
      reader: createMemoryReader({
        "demo.md": source,
        "private/draft.md": `---\npublish: ${published}\ndate: 2026-12-16\nslug: next\n---\n# 下一篇\n\n## Details\n\n未发布正文`,
      }),
      outDir,
    });
  const read = (file) => fs.readFileSync(path.join(outDir, file), "utf8");

  const first = await build(false);
  assert.equal(first.posts.length, 1);
  const pending = read("posts/demo.html");
  assert.equal(pending.match(/href="\.\.\/unpublished\.html"/g)?.length, 3);
  assert.match(pending, /href="demo\.html#Local_Section_0"/);
  assert.match(pending, /暂未发布">介绍<\/a>/);
  assert.match(pending, /暂未发布">相关笔记<\/a>/);
  assert.match(pending, /暂未发布">后续<\/a>/);
  assert.doesNotMatch(
    pending +
      read("unpublished.html") +
      read("rss.xml") +
      read("assets/posts.js") +
      read("posts/site-lib/metadata.json"),
    /private\/draft|未发布正文|next\.html/,
  );

  const second = await build(true);
  assert.equal(second.posts.length, 2);
  const live = read("posts/demo.html");
  assert.doesNotMatch(live, /unpublished\.html/);
  assert.equal(live.match(/href="private\/draft\.html#Details_0"/g)?.length, 2);
  assert.equal(live.match(/href="private\/draft\.html"/g)?.length, 1);
});
