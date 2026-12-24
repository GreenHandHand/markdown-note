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

test("protect source directories, unrelated files and changes to an old build", async t => {
  const dir = temporary(t);
  for (const dest of [vaultRoot, blogRoot, path.join(blogRoot, "src"), path.dirname(vaultRoot)]) {
    assert.throws(() => outputPath(dest), /拒绝/);
  }
  fs.writeFileSync(path.join(dir, "notes.md"), "important");
  const reader = data("内容");
  await assert.rejects(buildSite({ outDir: dir, reader }), /拒绝/);
  assert.equal(fs.readFileSync(path.join(dir, "notes.md"), "utf8"), "important");
  const outDir = path.join(dir, "preview");
  await buildSite({ outDir, reader });
  await buildSite({ outDir, reader });
  const original = fs.readFileSync(path.join(outDir, "index.html"));
  await assert.rejects(buildSite({ outDir, reader: data("$$\\badCommand$$") }), /校验失败/);
  assert.deepEqual(fs.readFileSync(path.join(outDir, "index.html")), original);
  fs.writeFileSync(path.join(outDir, "extra.md"), "important");
  await assert.rejects(buildSite({ outDir, reader }), /拒绝/);
  const alias = path.join(dir, "alias");
  fs.symlinkSync(outDir, alias, "dir");
  assert.throws(() => outputPath(alias), /拒绝/);
});

test("dry run never edits missing fields, metadata fills blanks once and preserves CRLF", async t => {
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

test("a website-only change or changed public metadata triggers a release diff", async t => {
  const { dir: repoDir, git } = repo(t);
  fs.mkdirSync(path.join(repoDir, ".blog"));
  const css = path.join(repoDir, ".blog", "theme.css");
  fs.writeFileSync(css, "body{}");
  fs.writeFileSync(path.join(repoDir, "demo.md"), article("正文"));
  git("add", "-A");
  git("commit", "-m", "initial");
  git("branch", "blog");
  assert.equal((await runCheck({ repoDir })).diff.siteChanged, false);
  fs.writeFileSync(css, "body{margin:0}");
  assert.equal((await runCheck({ repoDir })).diff.siteChanged, true);
  git("commit", "-am", "style only");
  const check = await runCheck({ repoDir, useHead: true });
  assert.equal(check.diff.siteChanged, true);
  assert.equal(check.diff.updated.length, 0);
  const original = await analyze("正文");
  const after = await analyzeSite({ reader: data("正文"), config: { ...loadConfig(), bio: "changed" } });
  assert.equal(computeReleaseDiff(after, original).siteChanged, true);
  for (const field of ["tags: [other]", "comments: false", "pinned_rank: 2", "order: 1"]) {
    assert.equal(computeReleaseDiff(await analyze("正文", field + "\n"), original).updated.length, 1);
  }
});

test("private files and bare wiki targets stay out of HTML, RSS, and search", async t => {
  const reader = createMemoryReader({
    "hidden-name.md": "---\npublish: false\ncomments: invalid\n---\n私人内容",
    "bad.md": "---\ninvalid: [\n---\n私人内容",
    "demo.md": article("请看未收录的 [[hidden-name]] 和 [[hidden-name|公开别名]]，这里还有一些补充信息。\n\n## [[hidden-name]]"),
  });
  const outDir = temporary(t);
  const x = await buildSite({ reader, outDir });
  assert.equal(x.posts.length, 1);
  assert.ok(x.warnings.some(w => w.includes("未公开双链")));
  assert.ok(x.warnings.some(w => w.includes("bad.md")));
  for (const file of ["assets/posts.js", "posts/post.html", "rss.xml"]) {
    const text = fs.readFileSync(path.join(outDir, file), "utf8");
    assert.doesNotMatch(text, /hidden-name|私人内容/);
    assert.match(text, /公开别名/);
  }
});

test("a closer untracked attachment cannot silently resolve to another tracked file", async () => {
  const reader = createMemoryReader({
    "notes/demo.md": article("![[figure.png]]"),
    "98_Assets/figure.png": "old",
  }, { "notes/figure.png": "new" });
  const x = await analyzeSite({ reader });
  assert.match(x.brokenRefs[0], /notes\/figure.png/);
  assert.equal(x.referencedAssets.size, 0);
});

test("callout with tight list, missing footnote and numbered math keep valid targets", async () => {
  const x = await analyze([
    "> [!tip] 条件", "> 1. 第一条", "> 2. 第二条", "^condition", "",
    "参见 [[#^condition|条件]]，这里缺少脚注[^missing]。", "",
    "$$", "\\begin{align}", "x&=1\\tag{1}\\\\", "y&=2\\tag{2}", "\\end{align}", "$$ ^formula", "",
    "参见 $\\ref{eq:2}$ 及 [[#^formula|上述公式]]。",
  ].join("\n"));
  const html = x.notes[0].html;
  assert.match(html, /<details[^>]+id="\^condition"/);
  assert.match(html, /id="eq-2"/);
  assert.match(html, /id="\^formula"/);
  assert.match(x.brokenRefs[0], /缺失脚注定义/);
  assert.doesNotMatch(html, /fn-missing/);
  assert.deepEqual(validatePages(new Map([["a.html", html]]), () => false), []);
});

test("output validation catches duplicate IDs, dangling anchors and missing assets", () => {
  const pages = new Map([["index.html", '<a href="next.html#gone">go</a><img src="missing.png">'],
    ["next.html", '<p id="x"></p><p id="x"></p>']]);
  assert.equal(validatePages(pages, () => false).length, 3);
});

test("summaries skip leading fragments, topic order overrides dates", async () => {
  const x = await analyze("从定义可以得到\n\n这是可以独立阅读的文章摘要，解释公式出现的原因和使用场景。");
  assert.match(x.posts[0].summary, /^这是可以/);
  const list = [{ title: "AC", date: "2026-01-01", order: 2 }, { title: "REINFORCE", date: "2026-01-02", order: 1 }];
  assert.equal(list.sort(compareTopicPosts)[0].title, "REINFORCE");
});

test("embedded private Markdown and ambiguous images are not published by filename", async () => {
  const reader = createMemoryReader({
    "notes/demo.md": article("![[secret-name.md]]\n\n![[pic.png]]\n\n![[unknown/other.png]]"),
    "secret-name.md": "private",
    "98_Assets/pic.png": "one",
    "97_Excalidraw/pic.png": "two",
    "97_Excalidraw/other.png": "wrong fallback",
  });
  const x = await analyzeSite({ reader });
  assert.doesNotMatch(x.notes[0].html, /secret-name|<img/);
  assert.equal(x.referencedAssets.size, 0);
  assert.ok(x.brokenRefs.some(message => message.includes("同名附件")));
});

test("reader keeps a separate TOC, passes Giscus settings and isolates footnotes", async t => {
  const outDir = temporary(t);
  const reader = data("## Section\n\nText[^one]\n\n[^one]: Note");
  const config = { ...loadConfig(), giscus: {
    enabled: true, repo: "test/example", repo_id: "r", category_id: "c", category: "FAQ",
    mapping: "pathname", strict: "1", reactions_enabled: "0", input_position: "bottom",
    lang: "en", theme_light: "day", theme_dark: "night",
  } };
  await buildSite({ reader, outDir, config });
  const html = fs.readFileSync(path.join(outDir, "posts/post.html"), "utf8");
  assert.match(html, /<aside class="reader-toc">/);
  assert.match(html, /<aside class="footnote-item"/);
  for (const field of ['mapping="pathname"', 'strict="1"', 'reactions-enabled="0"', 'lang="en"',
    'theme-light="day"', 'theme-dark="night"', 'input-position="bottom"']) {
    assert.ok(html.includes("data-" + field));
  }
  const css = fs.readFileSync(path.join(outDir, "assets/reader.css"), "utf8");
  assert.doesNotMatch(css, /\.focus\s+aside/);
  assert.match(css, /\.focus \.reader-toc/);
});

test("inline footnotes support nested wikilinks and math while hiding private bare links", async t => {
  const outDir = temporary(t);
  const reader = createMemoryReader({
    "secret.md": "---\npublish: false\n---\n私密草稿",
    "target.md": "---\npublish: true\ndate: 2026-12-20\nslug: target\n---\n# 目标文章\n\n## 核心定理\n\n充分展开的目标正文说明。",
    "demo.md": article("正文==重点==与 P<sub>1</sub> 结论^[参见 [[target#核心定理|核心定理证明]]、[[secret]] 与公式 $a_1 + b_1$]。"),
  });
  const res = await buildSite({ reader, outDir });
  const html = fs.readFileSync(path.join(outDir, "posts/post.html"), "utf8");
  assert.match(html, /<mark>重点<\/mark>与 P<sub>1<\/sub> 结论<sup class="fn-ref" id="fnref-inline-1"><a href="#%5Efn-inline-1">\[1\]<\/a><\/sup>/);
  assert.match(html, /<aside class="footnote-item" id="\^fn-inline-1"><span class="footnote-label">\[1\]<\/span><div class="footnote-body"><p>参见 <a href="target\.html#%E6%A0%B8%E5%BF%83%E5%AE%9A%E7%90%86">核心定理证明<\/a>、<a href="\.\.\/unpublished\.html" class="unpublished" title="暂未发布">相关笔记<\/a> 与公式 <span class="katex">/);
  assert.doesNotMatch(html, /secret|\[\[/);
  assert.doesNotMatch(res.posts.find(p => p.slug === "post").summary, /核心定理证明|secret/);
});

test("GFM tables preserve pipes inside inline math and wikilinks including escaped pipes", async t => {
  const outDir = temporary(t);
  const reader = createMemoryReader({
    "b.md": "---\npublish: true\ndate: 2026-12-20\nslug: b\n---\n# 文章B\n\n用于测试表格内双链跳转的正文内容。",
    "a.md": article("| 名称 | 说明 |\n| --- | --- |\n| 条件概率 | 分布 $p(a|b)$ 详见 [[b|文章B]] 与 [[b\\|转义别名]] |\n"),
  });
  await buildSite({ reader, outDir });
  const html = fs.readFileSync(path.join(outDir, "posts/post.html"), "utf8");
  assert.match(html, /<td>条件概率<\/td>/);
  assert.match(html, /<a href="b\.html">文章B<\/a>/);
  assert.match(html, /<a href="b\.html">转义别名<\/a>/);
  assert.ok(html.includes('class="katex"'));
});

test("missing eqref degrades without crashing build or double-counting, and .DS_Store never bricks dist", async t => {
  const outDir = path.join(temporary(t), "site");
  const reader = data("参见未定义公式 $\\ref{eq:99}$。\n\n[^dup]: 第一处\n\n[^dup]: 第二处");
  const built = await buildSite({ outDir, reader });
  assert.ok(built.brokenRefs.some(msg => msg.includes("缺失公式编号 · eq-99")));
  assert.ok(built.brokenRefs.some(msg => msg.includes("重复脚注定义 · dup")));

  // Simulate macOS Finder dropping .DS_Store into dist/
  fs.writeFileSync(path.join(outDir, ".DS_Store"), "finder-metadata");
  await buildSite({ outDir, reader });
});

test("multiline list block IDs inside callouts, public heading wikilinks, and BOM publish typos behave safely", async () => {
  const reader = createMemoryReader({
    "矩阵.md": "---\npublish: true\ndate: 2026-12-20\nslug: matrix\n---\n# 矩阵\n\n矩阵基础正文描述信息。",
    "demo.md": article([
      "## [[矩阵]] 的性质",
      "",
      "> [!note] 汇总",
      "> - 第一条",
      ">   续行说明 ^item1",
      "> - 第二条 ^item2",
      "",
      "跳转 [[#^item1|条目一]] 与 [[#矩阵 的性质]]。",
    ].join("\n")),
  });
  const res = await analyzeSite({ reader });
  const demo = res.notes.find(n => n.slug === "post");
  assert.deepEqual([...demo.diagnostics.brokenRefs], []);
  assert.match(demo.html, /<h2 id="矩阵-的性质"><a href="matrix\.html">矩阵<\/a> 的性质<\/h2>/);
  assert.match(demo.html, /<li id="\^item1">/);
  assert.match(demo.html, /<li id="\^item2">/);

  // UTF-8 BOM + publish: true with broken YAML or string "true" must throw, never silently unpublish
  await assert.rejects(
    analyzeSite({ reader: createMemoryReader({ "bom.md": "\uFEFF---\npublish: true\nbad: [\n---\n正文" }) }),
    /YAML|bad|can not|unexpected/i,
  );
  await assert.rejects(
    analyzeSite({ reader: createMemoryReader({ "str.md": "---\npublish: 'true'\ndate: 2026-12-20\nslug: s\n---\n正文" }) }),
    /publish 属性需要布尔值/,
  );
});

test("Mermaid is local, loaded only on diagram pages and preserves the source fallback", async t => {
  const outDir = temporary(t);
  const reader = createMemoryReader({
    "notes/diagram.md": article([
      "# Diagram", "", "> [!note]- chart", "> ```mermaid",
      "> flowchart LR", "> A --> B", "> ```",
    ].join("\n")),
    "notes/plain.md": article("# Other\n\n```js\nconst mermaid = true;\n```").replace("slug: post", "slug: other"),
  });
  await buildSite({ reader, outDir });
  const read = name => fs.readFileSync(path.join(outDir, name), "utf8");
  const diagram = read("posts/post.html");
  assert.match(diagram, /<script defer src="\.\.\/assets\/mermaid\.min\.js"><\/script>/);
  assert.match(diagram, /<code class="language-mermaid">flowchart LR\nA --&gt; B/);
  assert.ok(fs.statSync(path.join(outDir, "assets/mermaid.min.js")).size > 0);
  assert.match(read("assets/mermaid-license.txt"), /MIT/);
  for (const page of ["index.html", "posts/other.html"]) {
    assert.doesNotMatch(read(page), /mermaid\.min\.js/);
  }
});

test("unpublished links keep safe labels and resolve to the actual article once published", async t => {
  const outDir = temporary(t);
  const source = article([
    "[[private/draft#Details|介绍]]，[[private/draft]] 和 [后续](private/draft.md#Details)。",
    "", "## Local", "", "[[#Local]]",
  ].join("\n"));
  const build = published => buildSite({
    reader: createMemoryReader({
      "demo.md": source,
      "private/draft.md": `---\npublish: ${published}\ndate: 2026-12-16\nslug: next\n---\n# 下一篇\n\n## Details\n\n未发布正文`,
    }),
    outDir,
  });
  const read = file => fs.readFileSync(path.join(outDir, file), "utf8");
  const first = await build(false);
  assert.equal(first.posts.length, 1);
  const pending = read("posts/post.html");
  assert.equal(pending.match(/href="\.\.\/unpublished\.html"/g)?.length, 3);
  assert.match(pending, /href="#Local"/);
  assert.match(pending, /暂未发布">介绍<\/a>/);
  assert.match(pending, /暂未发布">后续<\/a>/);
  assert.doesNotMatch(pending + read("unpublished.html") + read("rss.xml") + read("assets/posts.js"),
    /private\/draft|未发布正文|Details|next\.html/);
  assert.match(read("unpublished.html"), /content="noindex"/);
  const second = await build(true);
  assert.equal(second.posts.length, 2);
  const live = read("posts/post.html");
  assert.doesNotMatch(live, /unpublished\.html/);
  assert.equal(live.match(/href="next\.html#Details"/g)?.length, 2);
});
