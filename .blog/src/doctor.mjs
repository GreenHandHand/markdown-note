import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import { findObsidianCli } from "./exporter.mjs";
import { inspectPlugins } from "../patches/upstream.mjs";

const root = fs.realpathSync(fileURLToPath(new URL("../../", import.meta.url)));
const git = (...args) => execFileSync("git", ["-C", root, ...args], {
  encoding: "utf8", stdio: ["ignore", "pipe", "pipe"],
}).trim();

async function check(label, action) {
  try {
    console.log("✓", label, await action());
  } catch (error) {
    console.error("✗", label, error.message);
    process.exitCode = 1;
  }
}

await check("Node.js", () => {
  if (Number(process.versions.node.split(".")[0]) < 22) throw Error("需要 Node.js 22 或更高版本");
  return process.version;
});
await check("Git", () => {
  if (fs.realpathSync(git("rev-parse", "--show-toplevel")) !== root) throw Error("请在完整的笔记仓库中运行");
  return `${git("--version")} · ${git("branch", "--show-current")}`;
});
await check("依赖", async () => {
  try { await import("js-yaml"); }
  catch { throw Error("请在 .blog 下执行 npm ci --ignore-scripts"); }
  return "js-yaml";
});
await check("Obsidian CLI 文件", () => {
  const cli = findObsidianCli();
  if (!cli) throw Error("请设置 OBSIDIAN_CLI 为可执行文件的绝对路径");
  return cli;
});
await check("插件和补丁", () => {
  const { versions } = inspectPlugins(root);
  return Object.entries(versions).map(([id, version]) => `${id}@${version}`).join(", ");
});
await check("Pages 目标", async () => {
  const { pagesRemote } = await import("./build.mjs");
  const remote = pagesRemote();
  if (!git("remote").split("\n").includes(remote)) throw Error("未配置远端 " + remote);
  if (git("remote", "get-url", remote) !== git("remote", "get-url", "--push", "--all", remote)) {
    throw Error("请为 Pages 配置独立且唯一的远端地址");
  }
  return `${remote}/gh-pages`;
});
console.log("仅检查本机文件和配置，未连接桌面应用或远端。");
