import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";

const project = fs.realpathSync(fileURLToPath(new URL("../", import.meta.url)));
const vault = path.dirname(project);
const marker = ".blog-output-v1";
const isIgnorableOsFile = (file) => path.basename(file) === ".DS_Store";
const inside = (parent, child) => child === parent || child.startsWith(parent + path.sep);

// Never remove unknown or externally changed files, even inside an old build.
export function inventory(dir) {
  const hash = createHash("sha256");
  for (const file of fs.readdirSync(dir, { recursive: true }).sort()) {
    const full = path.join(dir, file);
    const stat = fs.lstatSync(full);
    if (stat.isSymbolicLink() || !(stat.isDirectory() || stat.isFile())) {
      throw Error("输出目录存在非普通文件：" + file);
    }
    if (file === marker || isIgnorableOsFile(file)) continue;
    hash.update(JSON.stringify([file, stat.isDirectory() ? -1 : stat.size]));
    if (stat.isFile()) hash.update(fs.readFileSync(full));
  }
  return hash.digest("hex");
}

export function outputPath(value) {
  const requested = path.resolve(value);
  let ancestor = requested;
  while (!fs.existsSync(ancestor)) ancestor = path.dirname(ancestor);
  const dest = path.resolve(fs.realpathSync(ancestor), path.relative(ancestor, requested));
  if (fs.lstatSync(requested, { throwIfNoEntry: false })?.isSymbolicLink() ||
      dest === path.parse(dest).root || inside(dest, vault) ||
      (inside(vault, dest) && dest !== path.join(project, "dist"))) {
    throw Error("拒绝覆盖受保护的目录：" + requested);
  }
  verifyOutput(dest);
  return dest;
}

export function verifyOutput(dir) {
  const stat = fs.lstatSync(dir, { throwIfNoEntry: false });
  if (!stat) return;
  if (!stat.isDirectory()) throw Error("输出路径必须是普通目录：" + dir);
  if (!fs.readdirSync(dir).filter((f) => !isIgnorableOsFile(f)).length) return;
  const stamp = path.join(dir, marker);
  if (!fs.lstatSync(stamp, { throwIfNoEntry: false })?.isFile() ||
      fs.readFileSync(stamp, "utf8") !== inventory(dir)) {
    throw Error("拒绝覆盖非博客目录或已修改的构建产物，请先移走旧目录：" + dir);
  }
}

export function installOutput(staging, dest) {
  fs.writeFileSync(path.join(staging, marker), inventory(staging), { flag: "wx" });
  verifyOutput(dest);
  if (!fs.existsSync(dest)) return fs.renameSync(staging, dest);
  const backup = staging + "-previous";
  fs.renameSync(dest, backup);
  try {
    fs.renameSync(staging, dest);
  } catch (error) {
    fs.renameSync(backup, dest);
    throw error;
  }
  verifyOutput(backup);
  fs.rmSync(backup, { recursive: true });
}
