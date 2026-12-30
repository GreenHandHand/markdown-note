import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";

// Fingerprint only code used by the native adapter and markup repairs.
// A version number is informational. Never learn new baselines during builds.
const contracts = [
  ["Website", "var Website = class {", "\n  refreshUpdatedFilesList() {", "cfc4def3ca3c5bce9985db8047ea26e845400be69a9da6d866ef93c4bd333cc1"],
  ["Webpage", "var Webpage = class extends Attachment {", "\n  dispose() {", "f5ee3a814252a02554294d1746fe0c04679496aa892674385add3898b86f3b7e"],
  ["Index", "var Index = class {", "\n// src/plugin/features/graph-view.ts", "564b0cdbb9def19334c250b4e32d7cbb966ef07ee189259ce1fe421ace344da1"],
  ["batch", "var MarkdownRendererAPI;", "\n// src/plugin/settings/settings-components.ts", "69abaeae5c4ce072fefbe27df287a671f66158a827646d87bcb54d646c2d07e4"],
  ["exportFiles", "  static async exportFiles(files, destination, saveFiles, deleteOld) {", "\n  static async exportFolder(", "d35523ebe1a39624310aeda81b436dd52bed7da2d2ee7b1938e9c53aaaba1cdf"],
];
const hash = (code) => createHash("sha256").update(code).digest("hex");
// Both reviewed implementations emit the same div/span citation markup.
const citationDigests = new Set([
  "6509b1804fb2fd1913ce113642ed3a8c4ffd5efec443e0a1c08b4b3fbb7ae43d", // 1.3.9: document.createElement
  "702ff0529b190f7dfd2057fd0293e0fb991db7d2893349d11a7720a029c53528", // 1.3.12: createDiv/createSpan
]);
export const pluginIds = ["webpage-html-export", "equation-citator", "obsidian-excalidraw-plugin",
  "pseudocode-in-obs", "sidenote-primitive", "markdown-component-blocks"];

export function verifyUpstream(id, version, source) {
  const code = source.replaceAll("\r\n", "\n");
  const fail = (label) => {
    throw Error(`${id} ${version} / ${label} 上游代码已变化，请更新补丁或确认修复后移除补丁`);
  };
  if (id === "webpage-html-export") {
    for (const [label, start, end, digest] of contracts) {
      const pos = code.indexOf(start);
      const stop = code.indexOf(end, pos);
      if (pos < 0 || pos !== code.lastIndexOf(start) || stop < 0 || hash(code.slice(pos, stop)) !== digest) fail(label);
    }
  }
  if (id === "equation-citator") {
    const fragments = [...code.matchAll(/em-math-citation-container/g)]
      .map(({ index }) => code.slice(index - 60, index + 200));
    if (!citationDigests.has(hash(fragments.join("\n")))) fail("公式引用");
  }
}

export function inspectPlugins(root) {
  const folder = path.join(root, ".obsidian");
  const registry = path.join(folder, "community-plugins.json");
  if (!fs.existsSync(registry)) throw Error("请在 Obsidian 打开当前仓库并启用社区插件，参阅 .blog/MIGRATION.md");
  const enabled = JSON.parse(fs.readFileSync(registry, "utf8"));
  const versions = {};
  const digest = createHash("sha256");
  for (const id of pluginIds) {
    const dir = path.join(folder, "plugins", id);
    if (!enabled.includes(id) || !fs.existsSync(path.join(dir, "manifest.json"))) {
      throw Error(`请安装并启用 Obsidian 插件 ${id}`);
    }
    const { version } = JSON.parse(fs.readFileSync(path.join(dir, "manifest.json"), "utf8"));
    const code = fs.readFileSync(path.join(dir, "main.js"), "utf8");
    verifyUpstream(id, version, code);
    versions[id] = version;
    digest.update(id).update(version).update(code);
    for (const file of ["styles.css", "data.json"]) {
      if (fs.existsSync(path.join(dir, file))) digest.update(fs.readFileSync(path.join(dir, file)));
    }
  }
  for (const file of ["app.json", "appearance.json", "community-plugins.json"]) {
    if (fs.existsSync(path.join(folder, file))) digest.update(fs.readFileSync(path.join(folder, file)));
  }
  return { versions, digest: digest.digest("hex") };
}
