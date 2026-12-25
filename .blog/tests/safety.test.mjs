import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { createMemoryReader } from "../src/content.mjs";
import { analyzeSite, buildSite, manifestToBaseline } from "../src/site.mjs";
import { computeReleaseDiff, runRelease } from "../src/build.mjs";
import { exportPublishedNotesViaObsidian } from "../src/exporter.mjs";
import { exportBatch } from "../patches/obsidian-export.mjs";
import { verifyUpstream } from "../patches/upstream.mjs";
import { edits, patchWebpageRuntimeScripts } from "../patches/runtime.mjs";
import { validatePages } from "../src/validate.mjs";
import { createMockObsidianExporter } from "./helpers.mjs";

function temporary(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "blog-test-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}
const article = (body) => "---\npublish: true\ndate: 2026-12-24\nslug: one\n---\n# Public\n" + body;
const mock = createMockObsidianExporter();

test("runtime patch rejects removed, duplicate and already-fixed targets before writing either script", async (t) => {
  const dir = temporary(t);
  for (const replacement of ["", edits.at(-1)[2].repeat(2), edits.at(-1)[3]]) {
    await mock({ targetPostsDir: dir, notes: [] });
    const lib = path.join(dir, "site-lib");
    const js = path.join(lib, "scripts/webpage.js");
    const worker = path.join(lib, "scripts/graph-render-worker.js");
    const original = fs.readFileSync(js, "utf8");
    fs.writeFileSync(worker, fs.readFileSync(worker, "utf8").replace(edits.at(-1)[2], replacement));
    assert.throws(() => patchWebpageRuntimeScripts(lib, "1", "2.0"), /2\.0.*graph-hover.*更新补丁/);
    assert.equal(fs.readFileSync(js, "utf8"), original);
  }
  assert.throws(() => verifyUpstream("equation-citator", "2", "changed"), /更新补丁/);
  assert.throws(() => verifyUpstream("webpage-html-export", "2", "changed"), /更新补丁/);
});

test("public export strips raw files, private metadata, source paths, and keeps release diff stable", async (t) => {
  const outDir = temporary(t);
  const reader = createMemoryReader({ "foo.md": article("hello") });
  const result = await buildSite({ reader, outDir, quiet: true, exportPosts: async (args) => {
    await mock(args);
    const dir = path.join(args.targetPostsDir, "site-lib");
    const file = path.join(dir, "metadata.json");
    const meta = JSON.parse(fs.readFileSync(file));
    Object.assign(meta, { vaultName: "private-vault", exportRoot: "/Users/example/private" });
    meta.fileInfo["foo.html"].data = "private-data";
    meta.webpages["foo.html"].description = "private-data";
    fs.writeFileSync(file, JSON.stringify(meta));
    fs.writeFileSync(path.join(dir, "search-index.json"), "private-data");
    fs.writeFileSync(path.join(args.targetPostsDir, "extra.png"), "private-data");
  }});
  const data = fs.readFileSync(path.join(outDir, "manifest.json"), "utf8");
  assert.doesNotMatch(data, /foo\.md|"config"|"key"/);
  const diff = computeReleaseDiff(result, manifestToBaseline(JSON.parse(data)));
  assert.equal(diff.siteChanged, false);
  assert.equal(diff.updated.length + diff.changedAssets.length, 0);
  assert.doesNotMatch(fs.readFileSync(path.join(outDir, "posts/site-lib/metadata.json"), "utf8"),
    /private-|sourcePath|foo\.md|\/Users/);
  for (const file of ["site-lib/search-index.json", "extra.png"]) assert.ok(!fs.existsSync(path.join(outDir, "posts", file)));
});

test("invalid exports leave the last validated output intact", async (t) => {
  const outDir = temporary(t);
  const reader = createMemoryReader({ "foo.md": article("ok") });
  await buildSite({ outDir, reader, quiet: true, exportPosts: mock });
  const index = path.join(outDir, "index.html");
  const diagram = createMemoryReader({ "foo.md": article("~~~mermaid\ngraph TD\n~~~") });
  await assert.rejects(buildSite({ outDir, reader: diagram, quiet: true, exportPosts: mock }), /Mermaid/);
  const before = fs.readFileSync(index);
  for (const text of ["![[private]]", "![[unknown.png]]"]) {
    await assert.rejects(buildSite({ outDir, reader: createMemoryReader({ "foo.md": article(text) }),
      quiet: true, exportPosts: mock }), /发布内容检查失败/);
  }
  await assert.rejects(buildSite({ outDir, reader, quiet: true, exportPosts: async (args) => {
    await mock(args);
    fs.appendFileSync(path.join(args.targetPostsDir, "foo.html"), "/Users/example/private.md");
  }}), /本机路径/);
  assert.deepEqual(fs.readFileSync(index), before);
  for (const tag of ['<div class="mermaid">graph TD</div>', "<mjx-merror>", "<a href='javascript:void(0)'>"]) {
    assert.ok(validatePages(new Map([["index.html", tag]]), () => true).length);
  }
});

test("native export uses a temporary options object and restores settings even when cancelled", async () => {
  const opts = Object.fromEntries(["document", "fileNavigation", "search", "graphView", "outline",
    "backlink", "themeToggle", "linkPreview", "properties", "customHead", "rss"].map((key) => [key + "Options", {}]));
  const saved = JSON.stringify(opts);
  const events = [];
  const attachment = (kind) => ({ download: async () => events.push(kind) });
  const plugin = {
    settings: { exportOptions: opts }, internalAPI: {}, Path: class {},
    api: { beginBatch(o) { assert.notEqual(o, opts); }, endBatch() { events.push("end"); } },
    Website: class {
      async load() { return this; }
      async build() {
        return { index: { webpages: [], updatedFiles: [], newFiles: [attachment("image")],
          websiteDataAttachment: () => attachment("meta"), indexDataAttachment: () => attachment("index") } };
      }
    },
  };
  const app = { plugins: { plugins: { "webpage-html-export": plugin } },
    vault: { adapter: { basePath: "/vault" }, getAbstractFileByPath: (key) => ({ path: key }) } };
  const args = { root: "/vault", keys: ["one.md"], versions: {} };
  await exportBatch(app, args);
  assert.deepEqual(events, ["image", "meta", "index", "end"]);
  plugin.internalAPI.cancelled = true;
  await assert.rejects(exportBatch(app, args), /取消/);
  assert.equal(plugin.settings.exportOptions, opts);
  assert.equal(JSON.stringify(opts), saved);
  assert.equal(events.length, 5);
});

test("cache rejects stale sources, forces changed pages, isolates failed batches and plugin changes", async (t) => {
  const dir = temporary(t);
  const notes = [{ key: "one.md", sourceHash: "first", post: { title: "title" }, rawBody: "a" }];
  const opts = { notes, config: {}, vaultRoot: dir, cacheDir: path.join(dir, "cache"),
    targetPostsDir: path.join(dir, "output"), quiet: true, referencedAssets: new Map(),
    plugins: { digest: "a", versions: { "webpage-html-export": "1.9.2" } },
    run: ({ destination }) => mock({ targetPostsDir: destination, notes }) };
  const build = (overrides) => exportPublishedNotesViaObsidian({ ...opts, ...overrides });
  (await build()).commit();
  await build({ skipExport: true });
  notes[0].sourceHash = "second";
  await assert.rejects(build({ skipExport: true }), /过期/);
  await assert.rejects(build({ run: async ({ destination }) => {
    assert.equal(fs.existsSync(path.join(destination, "one.html")), false);
    throw Error("cancel");
  }}), /cancel/);
  notes[0].sourceHash = "first";
  await build({ skipExport: true });
  opts.plugins.digest = "b";
  await assert.rejects(build({ skipExport: true }), /过期/);
  (await build({ run: async ({ destination }) => {
    assert.deepEqual(fs.readdirSync(destination), []);
    await opts.run({ destination });
  }})).commit();
});

test("Excalidraw source changes invalidate an unchanged SVG", async () => {
  const analyze = (body) => analyzeSite({ reader: createMemoryReader({
    "one.md": article("![[diagram.excalidraw]]"),
    "diagram.excalidraw.md": body, "diagram.excalidraw.svg": "<svg/>",
  }) });
  const diff = computeReleaseDiff(await analyze("a"), await analyze("b"));
  assert.equal(diff.updated.length, 1);
  assert.equal(diff.changedAssets.length, 1);
});

test("an independent Pages remote rejects a concurrent first push and never receives master", async (t) => {
  const dir = temporary(t);
  const remote = path.join(dir, "pages.git");
  const repoDir = path.join(dir, "vault");
  const outDir = path.join(dir, "dist");
  const git = (...args) => execFileSync("git", args, { cwd: dir, encoding: "utf8",
    env: { ...process.env, GIT_ALLOW_PROTOCOL: "file" } }).trim();
  git("init", "--bare", remote);
  git("init", "-b", "master", repoDir);
  git("-C", repoDir, "remote", "add", "pages", remote);
  fs.writeFileSync(path.join(repoDir, "one.md"), article("ok"));
  git("-C", repoDir, "add", ".");
  git("-C", repoDir, "-c", "user.name=Test", "-c", "user.email=test@localhost", "commit", "-m", "init");
  const previous = process.env.BLOG_PAGES_REMOTE;
  process.env.BLOG_PAGES_REMOTE = "pages";
  t.after(() => {
    if (previous === undefined) delete process.env.BLOG_PAGES_REMOTE;
    else process.env.BLOG_PAGES_REMOTE = previous;
  });
  let other;
  const options = { repoDir, outDir, autoYes: true, exportPosts: async (args) => {
    await mock(args);
    git("-C", repoDir, "push", "pages", "HEAD:refs/heads/gh-pages");
    other = git("-C", remote, "rev-parse", "gh-pages");
  }};
  await assert.rejects(runRelease(options), /推送失败/);
  assert.equal(git("-C", remote, "rev-parse", "gh-pages"), other);
  assert.equal(git("-C", remote, "branch", "--format=%(refname:short)"), "gh-pages");
  await assert.rejects(runRelease(options), /停止发布/);
});
