// Serialized into the desktop CLI. Webpage 1.9.2 writes to Settings.exportOptions
// in its constructors, so all native calls share a disposable copy for this batch.
export async function exportBatch(app, { root, keys, destination, siteTitle, versions }) {
  const normalize = (s) => String(s).replaceAll("\\", "/").normalize("NFC");
  if (normalize(app.vault.adapter.basePath) !== normalize(root)) throw Error("Obsidian 当前笔记库路径不匹配");
  for (const [id, version] of Object.entries(versions)) {
    if (app.plugins.plugins[id]?.manifest?.version !== version) throw Error(id + " 未启用或版本不同，请重启并检查补丁");
  }
  const p = app.plugins.plugins["webpage-html-export"];
  if (p.internalAPI.batchStarted) throw Error("已有导出任务正在运行");
  const files = keys.map((key) => {
    const file = app.vault.getAbstractFileByPath(key);
    if (!file || normalize(file.path) !== key) throw Error("Obsidian 未索引文件 " + key);
    return file;
  });
  const original = p.settings.exportOptions;
  const clone = (value) => {
    if (Array.isArray(value)) return value.map(clone);
    if (!value || typeof value !== "object") return value;
    const copy = Object.create(Object.getPrototypeOf(value));
    for (const [key, field] of Object.entries(value)) copy[key] = clone(field);
    return copy;
  };
  const o = clone(original);
  o.exportPath = destination;
  o.siteName = siteTitle;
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
  o.filesToExport = keys;
  o.rssOptions.enabled = false;
  try {
    p.settings.exportOptions = o;
    await p.api.beginBatch(o);
    const site = await new p.Website(new p.Path(destination)).load(files);
    const built = await site.build();
    if (!built || p.internalAPI.cancelled || p.internalAPI.errorInBatch) throw Error("原生导出失败或已取消，请检查插件日志");
    const index = built.index;
    const pages = new Set(index.webpages);
    for (const file of new Set([...index.newFiles, ...index.updatedFiles])) {
      if (!pages.has(file)) await file.download();
    }
    await index.websiteDataAttachment().download();
    await index.indexDataAttachment().download();
    if (p.internalAPI.cancelled || p.internalAPI.errorInBatch) throw Error("导出写入失败");
  } finally {
    try { p.api.endBatch(); }
    finally { p.settings.exportOptions = original; }
  }
}
