import fs from "node:fs";
import path from "node:path";

const libraryFile = /^site-lib\/(?:fonts\/[^/]+\.(?:woff2?|ttf|otf)|media\/(?:external-link(?:-rtl)?\.svg|favicon\.png)|scripts\/(?:webpage\.js|graph-render-worker\.js|graph-wasm\.(?:wasm|js)|blog-enhance\.js)|styles\/(?:theme|snippets|other-plugins|obsidian|global-variable-styles|main-styles|blog-modern-override)\.css|html\/custom-head-content-content\.html|metadata\.json)$/;

export function pruneExport(postsDir, meta, published, assets) {
  const allowed = new Set();
  for (const rel of published) {
    for (const file of meta.webpages[rel]?.attachments || []) {
      const src = meta.fileInfo?.[file]?.sourcePath?.normalize("NFC");
      if (assets.has(src) && /\.(?:png|svg|jpe?g|webp|gif|avif)$/i.test(file)) allowed.add(file);
    }
  }
  const kept = new Set();
  for (const rel of fs.readdirSync(postsDir, { recursive: true })) {
    const key = String(rel).split(path.sep).join("/").normalize("NFC");
    const file = path.join(postsDir, rel);
    if (!fs.lstatSync(file).isFile()) continue;
    if (published.has(key) || libraryFile.test(key) || allowed.has(key)) kept.add(key);
    else fs.unlinkSync(file);
  }
  return kept;
}

export function publicMetadata(meta, notes, files, config) {
  const pages = new Set(notes.map((n) => n.exportRel));
  const keep = (key) => files.has(String(key).split("#")[0]);
  const webpages = Object.create(null);
  for (const { exportRel, post } of notes) {
    const w = meta.webpages[exportRel];
    webpages[exportRel] = {
      title: post.title, icon: "", description: post.summary, exportPath: exportRel,
      type: w.type, pathToRoot: w.pathToRoot, showInTree: w.showInTree,
      treeOrder: w.treeOrder, headers: [], inlineTags: [], frontmatterTags: post.tags, aliases: [],
      links: (w.links || []).filter(keep), backlinks: (w.backlinks || []).filter(keep),
      attachments: (w.attachments || []).filter(keep),
    };
  }
  const attachments = (meta.attachments || []).filter(keep);
  const fileInfo = Object.fromEntries(attachments.map((key) => [key, {
    exportPath: key, type: meta.fileInfo?.[key]?.type,
    backlinks: (meta.fileInfo?.[key]?.backlinks || []).filter(keep),
  }]));
  const featureOptions = JSON.parse(JSON.stringify(meta.featureOptions || {}, (key, val) =>
    /^(?:info_|sourcePath|includePath|exportRoot|vaultName|data$)/i.test(key) ? undefined : val));
  return {
    siteName: config.site_title, pluginVersion: meta.pluginVersion, featureOptions,
    bodyClasses: meta.bodyClasses, hasFavicon: meta.hasFavicon, themeName: meta.themeName,
    webpages, fileInfo: { ...fileInfo, ...webpages }, sourceToTarget: {},
    shownInTree: (meta.shownInTree || []).filter((key) => pages.has(key)),
    allFiles: [...pages, ...attachments], attachments,
  };
}
