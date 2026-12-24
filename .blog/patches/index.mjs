import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
/**
 * Verify and apply temporary third-party dependency bug patches.
 *
 * Matrix enforced for every patch:
 *   reproduce() === true  && verify() === true   -> allow build
 *   reproduce() === false                        -> reject build (upstream fixed; delete patch)
 *   reproduce() === true  && verify() === false  -> reject build (patch ineffective; fix patch)
 *   any exception / non-boolean return           -> reject build (unknown behavior; re-verify)
 */
export function runPatchMatrix(patches, context = {}) {
  const applied = [];
  for (const patch of patches) {
    const label = patch?.name || "未命名补丁";
    if (
      !patch ||
      typeof patch.name !== "string" ||
      typeof patch.upstream !== "string" ||
      typeof patch.affectedVersions !== "string" ||
      typeof patch.reproduce !== "function" ||
      typeof patch.apply !== "function" ||
      typeof patch.verify !== "function"
    ) {
      throw new Error(`补丁定义不完整，请补充 name/upstream/affectedVersions/reproduce/apply/verify: ${label}`);
    }
    let reproduced;
    try {
      reproduced = patch.reproduce(context);
    } catch (err) {
      throw new Error(`补丁复现阶段出现未知行为，请重新验证 [${label}]: ${err.message}`);
    }
    if (typeof reproduced !== "boolean") {
      throw new Error(`补丁 reproduce() 必须返回布尔值，请重新验证 [${label}]`);
    }
    if (reproduced === false) {
      throw new Error(
        `上游已修复该问题，无需继续保留临时补丁，请删除补丁 [${label}] (${patch.upstream})`,
      );
    }
    let patchState;
    try {
      patchState = patch.apply(context);
    } catch (err) {
      throw new Error(`补丁应用失败，请检查补丁 [${label}]: ${err.message}`);
    }
    let verified;
    try {
      verified = patch.verify(context, patchState);
    } catch (err) {
      throw new Error(`补丁验证阶段出现未知行为，请重新验证 [${label}]: ${err.message}`);
    }
    if (typeof verified !== "boolean") {
      throw new Error(`补丁 verify() 必须返回布尔值，请重新验证 [${label}]`);
    }
    if (verified === false) {
      throw new Error(`补丁应用后仍未修复问题，请检查补丁 [${label}] (${patch.upstream})`);
    }
    applied.push({
      name: patch.name,
      upstream: patch.upstream,
      affectedVersions: patch.affectedVersions,
    });
  }
  return applied;
}
export async function loadAndVerifyPatches(patchesDir, context = {}) {
  if (!fs.existsSync(patchesDir)) return [];
  const entries = fs
    .readdirSync(patchesDir)
    .filter((f) => f.endsWith(".patch.mjs"))
    .sort();
  if (!entries.length) return [];
  const patches = [];
  for (const file of entries) {
    const mod = await import(pathToFileURL(path.join(patchesDir, file)).href);
    patches.push(mod.default);
  }
  return runPatchMatrix(patches, context);
}
