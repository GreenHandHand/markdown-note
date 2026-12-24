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
