# 换电脑和本地发布

## 新电脑第一次运行

使用完整的私有笔记仓库，在 `master` 分支工作。同步笔记、附件、Excalidraw 源文件和隐藏的 `.blog` 目录，包括 `patches` 与 `package-lock.json`。保留 Git 历史，避免浅克隆。不要迁移 `node_modules`、`dist`、`.export-cache` 或 `.build-*`。原生缓存包含未清洗的数据，只留在本机。

安装 Git、Node.js 22 或更高版本、Obsidian 桌面版。用 Obsidian 打开仓库根目录，在通用设置里启用命令行界面，等待索引完成。以下插件通常不会随这个仓库同步，括号里列出本次核对的版本。

- Webpage HTML Export（`webpage-html-export` 1.9.2）
- Equation Citator（`equation-citator` 1.3.12，补丁仍兼容 1.3.9）
- Excalidraw（`obsidian-excalidraw-plugin` 2.22.1）
- `pseudocode-in-obs` 1.6.5
- `sidenote-primitive` 0.2.1
- `markdown-component-blocks` 0.2.1

请从可信来源安装并启用插件。需要保持渲染一致时，另行同步使用的主题、CSS 片段和渲染设置。无需在插件里填写旧机器的导出路径。命令行会从项目位置确定笔记库，校验桌面端实际打开的目录。若自动查找失败，设置环境变量 `OBSIDIAN_CLI` 指向本机 CLI 可执行文件的绝对路径。Windows 可使用 Obsidian.com。不要把本机路径写入仓库。

在仓库根目录打开终端，macOS、Linux 和 Windows 共用下列 npm 命令。

```sh
cd .blog
npm ci --ignore-scripts
npm run doctor
npm test
npm run check
npm run build -- --full
npm run preview -- --skip-export
```

打开 [本地预览](http://127.0.0.1:8790/)。检查文章跳转、目录、公式引用、Mermaid、手绘图和关系图谱。按 Ctrl+C 退出。`doctor` 仅检查本机文件、版本和 Git 配置，首次完整构建才会连接 Obsidian。macOS 的双击入口仍然可用。仅预览时使用「本地预览.command」。

## 日常使用

- `npm run preview` 通过原生插件导出并启动预览。不要在导出期间编辑插件设置或同时导出。
- `npm run check` 和 `npm run release -- --dry-run` 只对照本地 Git 引用。预演不访问远端、不导出，也不推送。正式发布前会重新读取远端。
- `--skip-export` 仅供本地预览或构建复用已校验的缓存。选稿、插件、相关配置或附件变化会触发全量导出。旧版缓存不能直接复用。导出失败时，上次成功的缓存继续保留。等 Obsidian 任务结束后，可以清理忽略目录 `.export-cache` 下残留的 `batch-*`，不要删除自己的笔记。
- 插件升级后先重启 Obsidian，再运行 `npm run doctor` 和全量构建。出现「更新补丁」时按报错核对 `patches/upstream.mjs` 的接口指纹、`patches/obsidian-export.mjs` 的单次导出参数、`patches/native-markup.mjs` 的公式和块引用或 `patches/runtime.mjs` 的脚本片段。确认上游行为后修改或移除对应补丁并重测。不要直接修改插件或跳过校验。

## 准备上线时

默认目标为 `origin/gh-pages`。源仓库必须保持私有，发布脚本仅推送静态站点，`master` 继续独立备份。若希望公开站点仓库，建议为站点单独建立空仓库，在每台电脑用 `git remote add pages <站点仓库地址>` 添加远端，再为发布终端设置 `BLOG_PAGES_REMOTE=pages`。macOS/Linux 使用 `export BLOG_PAGES_REMOTE=pages`，PowerShell 使用 `$env:BLOG_PAGES_REMOTE="pages"`。环境变量只对继承该环境的程序生效，使用独立远端时请在同一终端运行发布命令并核对目标。换站点地址时同步更新 `site.config.json` 的 `site_url`。

先将源文件提交到 `master` 并同步私有仓库，保持工作区干净。正式发布命令 `npm run release` 会列出差异并等待确认。`npm run redeploy` 会强制全量重建并走同一流程。每次部署只保留一个静态提交。其他电脑抢先更新分支时会拒绝覆盖，请先同步笔记再重试。

首次创建 `gh-pages` 后，在站点仓库的 **Settings → Pages → Deploy from a branch** 选择 `gh-pages` 和 `/(root)`，保存一次即可。[GitHub Pages 发布源说明](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

发布前检查公开文件名。原生文章及附件 URL 仍含目录和文件名，已发布正文、可见别名、图片内容也会公开。未发布双链只显示公开标签并指向统一占位页。嵌入未发布笔记正文会中止构建。
