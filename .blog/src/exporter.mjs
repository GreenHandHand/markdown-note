import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function findObsidianCli() {
  for (const dir of (process.env.PATH || "").split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, "obsidian");
    if (fs.existsSync(candidate)) return candidate;
  }
  const macBin = "/Applications/Obsidian.app/Contents/MacOS/obsidian";
  if (fs.existsSync(macBin)) return macBin;
  const macBinUpper = "/Applications/Obsidian.app/Contents/MacOS/Obsidian";
  if (fs.existsSync(macBinUpper)) return macBinUpper;
  return null;
}

export function runObsidianEval(cli, vaultName, code, timeoutMs = 15000) {
  const args = vaultName ? [`vault=${vaultName}`, "eval", `code=${code}`] : ["eval", `code=${code}`];
  const out = execFileSync(cli, args, {
    encoding: "utf8",
    timeout: timeoutMs,
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
  return out.startsWith("=>") ? out.slice(2).trim() : out;
}

export function captureLiveMathJaxCss(vaultRoot) {
  const cli = findObsidianCli();
  if (!cli) return "";
  try {
    const vaultName = path.basename(fs.realpathSync(vaultRoot));
    const css = runObsidianEval(
      cli,
      vaultName,
      "document.getElementById('MJX-CHTML-styles')?.textContent || ''",
      4000,
    );
    return css.includes("mjx-container") ? css : "";
  } catch {
    return "";
  }
}

/**
 * Drive Obsidian Desktop's `webpage-html-export` plugin for the exact published note set,
 * caching raw exports in `.blog/.export-cache/posts` for fast ~3-5s incremental builds
 * and automatic full rebuilds whenever the published note set changes.
 */
export async function exportPublishedNotesViaObsidian({
  vaultRoot,
  cacheDir,
  targetPostsDir,
  publishedKeys,
  siteTitle,
  skipExport = false,
  forceFullExport = false,
  quiet = false,
}) {
  const realVaultRoot = fs.realpathSync(vaultRoot);
  const vaultName = path.basename(realVaultRoot);
  const cachePostsDir = path.join(cacheDir, "posts");
  const statePath = path.join(cacheDir, "state.json");
  const metaPath = path.join(cachePostsDir, "site-lib", "metadata.json");
  const sortedKeys = [...publishedKeys].sort();

  if (!skipExport) {
    const cli = findObsidianCli();
    if (!cli) {
      throw new Error(
        "未找到 obsidian CLI。请确保已启动 Obsidian 并在设置 → 通用 → 命令行界面中启用 obsidian CLI。",
      );
    }

    let prevState = null;
    if (fs.existsSync(statePath)) {
      try {
        prevState = JSON.parse(fs.readFileSync(statePath, "utf8"));
      } catch {
        prevState = null;
      }
    }

    const sameKeySet =
      prevState &&
      Array.isArray(prevState.keys) &&
      prevState.keys.length === sortedKeys.length &&
      prevState.keys.every((k, idx) => k === sortedKeys[idx]) &&
      prevState.siteTitle === siteTitle;

    let fullExport = forceFullExport || !sameKeySet || !fs.existsSync(metaPath);
    if (!fullExport) {
      try {
        const cachedMeta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
        const exportedSources = new Set(
          Object.values(cachedMeta.webpages || {})
            .map((w) => w?.sourcePath)
            .filter(Boolean),
        );
        if (sortedKeys.some((k) => !exportedSources.has(k))) fullExport = true;
      } catch {
        fullExport = true;
      }
    }

    if (fullExport) {
      fs.rmSync(cachePostsDir, { recursive: true, force: true });
    }
    fs.mkdirSync(cachePostsDir, { recursive: true });

    const onlyModifiedJs = fullExport ? "false" : "true";
    const jsSetup = `(async () => {
      const basePath = app.vault?.adapter?.basePath || '';
      if (basePath && basePath !== ${JSON.stringify(realVaultRoot)}) {
        throw new Error('Active Obsidian vault mismatch: ' + basePath);
      }
      const p = app.plugins?.plugins?.['webpage-html-export'];
      if (!p) throw new Error('Obsidian 中未启用 Webpage HTML Export 插件');
      const missing = ${JSON.stringify(sortedKeys)}.filter((f) => !app.vault.getAbstractFileByPath(f));
      if (missing.length) throw new Error('Obsidian 库索引中未找到文件: ' + missing.slice(0, 5).join(', '));
      const s = p.settings;
      const o = s.exportOptions;
      s.exportPreset = 'online';
      s.openAfterExport = false;
      s.onlyExportModified = ${onlyModifiedJs};
      s.deleteOldFiles = true;
      o.exportPath = ${JSON.stringify(cachePostsDir)};
      o.siteName = ${JSON.stringify(siteTitle)};
      o.inlineCSS = false;
      o.inlineFonts = false;
      o.inlineHTML = false;
      o.inlineJS = false;
      o.inlineMedia = false;
      o.inlineOther = false;
      o.slugifyPaths = true;
      o.combineAsSingleFile = false;
      o.documentOptions.documentWidth = '54rem';
      o.fileNavigationOptions.enabled = false;
      o.fileNavigationOptions.unavailable = false;
      o.searchOptions.enabled = false;
      o.searchOptions.unavailable = false;
      o.graphViewOptions.enabled = true;
      o.graphViewOptions.unavailable = false;
      o.graphViewOptions.displayTitle = '关系图谱';
      o.graphViewOptions.allowGlobalGraph = true;
      o.graphViewOptions.allowExpand = true;
      o.graphViewOptions.showOrphanNodes = true;
      o.graphViewOptions.attractionForce = 0.65;
      o.graphViewOptions.linkLength = 38;
      o.graphViewOptions.repulsionForce = 300;
      o.graphViewOptions.centralForce = 0.65;
      o.graphViewOptions.edgePruning = 100;
      o.graphViewOptions.minNodeRadius = 4;
      o.graphViewOptions.maxNodeRadius = 8.5;
      o.outlineOptions.enabled = true;
      o.backlinkOptions.enabled = true;
      o.themeToggleOptions.enabled = true;
      o.linkPreviewOptions.enabled = true;
      o.propertiesOptions.enabled = false;
      o.customHeadOptions.enabled = false;
      o.includePluginCss = ['pseudocode-in-obs', 'equation-citator', 'sidenote-primitive', 'markdown-component-blocks'];
      o.filesToExport = ${JSON.stringify(sortedKeys)};
      if (p.settingTab?.constructor?.saveSettings) {
        await p.settingTab.constructor.saveSettings();
      } else if (typeof p.saveData === 'function') {
        await p.saveData(p.settings);
      }
      app.commands.executeCommandById('webpage-html-export:export-html-vault');
      return 'STARTED';
    })()`;

    const modeLabel = fullExport ? "全量导出（含原生关系图谱）" : "增量导出";
    if (!quiet) {
      console.log(`[1/3] 正在通过 Obsidian (Webpage HTML Export) ${modeLabel} ${sortedKeys.length} 篇笔记...`);
    }
    const t0 = Date.now();
    let startOut;
    try {
      startOut = runObsidianEval(cli, vaultName, jsSetup, 20000);
    } catch (err) {
      throw new Error(
        `无法连接运行中的 Obsidian 实例（请确认 Obsidian 已打开当前笔记库）：${err.message}`,
      );
    }
    if (/Error:/i.test(startOut) && !startOut.includes("STARTED")) {
      throw new Error(`调用 Webpage HTML Export 失败：${startOut}`);
    }

    await sleep(750);
    const timeoutMs = 240000;
    while (Date.now() - t0 < timeoutMs) {
      const busyOut = runObsidianEval(
        cli,
        vaultName,
        "Boolean(app.plugins.plugins['webpage-html-export']?.internalAPI?.batchStarted)",
        10000,
      );
      if (busyOut.toLowerCase().includes("false")) break;
      await sleep(750);
    }
    if (Date.now() - t0 >= timeoutMs) {
      throw new Error("Webpage HTML Export 导出超时（超过 240 秒），请检查 Obsidian 窗口状态。");
    }

    if (fullExport) {
      try {
        runObsidianEval(
          cli,
          vaultName,
          "(async()=>{const p=app.plugins.plugins['webpage-html-export'];if(p){p.settings.onlyExportModified=true;await p.saveData(p.settings);}})()",
          6000,
        );
      } catch {
        // Non-fatal cleanup
      }
    }

    fs.writeFileSync(
      statePath,
      JSON.stringify({ keys: sortedKeys, siteTitle, updatedAt: new Date().toISOString() }, null, 2) +
        "\n",
    );
    if (!quiet) {
      console.log(`      导出完成（耗时 ${((Date.now() - t0) / 1000).toFixed(1)}s）`);
    }
  } else if (!quiet) {
    console.log(`[1/3] 已跳过 Obsidian 导出，直接基于缓存 ${cachePostsDir} 重构页面...`);
  }

  if (!fs.existsSync(metaPath)) {
    throw new Error(`未找到导出缓存 ${metaPath}，请先在 Obsidian 打开状态下执行一次完整构建。`);
  }

  fs.rmSync(targetPostsDir, { recursive: true, force: true });
  fs.cpSync(cachePostsDir, targetPostsDir, { recursive: true });
}
