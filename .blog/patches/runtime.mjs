import fs from "node:fs";
import path from "node:path";
import { runPatchMatrix } from "./index.mjs";

export const edits = [
  ["fragment-path", "webpage.js",
    '(ObsidianSite.document?.pathname?.split("#")[0]?.split("?")[0]??"")+(t??"")',
    '(ObsidianSite.document?.pathname?.split("#")[0]?.split("?")[0]??"")',
  ],
  ["decode-path", "webpage.js",
    ':t?.split("?")[0]?.split("#")[0]?.trim()??""',
    ':(()=>{const _p=t?.split("?")[0]?.split("#")[0]?.trim()??"";try{return decodeURIComponent(_p)}catch(_){return _p}})()',
  ],
  ["block-preview", "webpage.js",
    'o&&(this.sizerEl.innerHTML=o.getHeaderWithContentRecursive().map((t=>t.outerHTML)).join(""))',
    'if(o){this.sizerEl.innerHTML=o.getHeaderWithContentRecursive().map((t=>t.outerHTML)).join("")}else{let _bh=this.hash;try{_bh=decodeURIComponent(_bh)}catch(_){}const _be=this.sizerEl.querySelector("#"+CSS.escape(_bh.replace(/^#/,"")));if(_be){const _cl=_be.cloneNode(!0);if(_cl.classList?.contains("callout")){_cl.classList.remove("is-collapsed");const _cc=_cl.querySelector(".callout-content");if(_cc)_cc.style.display=""}this.sizerEl.innerHTML=_cl.outerHTML}}',
  ],
  ["heading-id", "webpage.js",
    'findByID(t){return t.startsWith("#")&&(t=t.substring(1)),this.find((e=>e.id===t))}',
    'findByID(t){let _r=t.startsWith("#")?t.substring(1):t;try{_r=decodeURIComponent(_r)}catch(_){}_r=_r.trim();const _ex=this.find((e=>e.id===_r||e._headerElement?.getAttribute("data-heading")===_r));if(_ex)return _ex;const _nm=s=>(s||"").trim().replace(/_\\d+$/,"").replace(/[\\s_]+/g,"_").replace(/[?？!！:：,，.。()（）]/g,"").toLowerCase(),_tg=_nm(_r);if(!_tg)return void 0;const _bn=this.find((e=>_nm(e.id)===_tg||_nm(e._headerElement?.getAttribute("data-heading"))===_tg||_nm(e._headerElement?.textContent)===_tg));if(_bn)return _bn;const _st=_tg.replace(/_?算法$/,"");return _st?this.find((e=>_nm(e._headerElement?.getAttribute("data-heading")).replace(/_?算法$/,"")===_st)):void 0}',
  ],
  ["scroll-target", "webpage.js",
    'scrollToHeader(t){console.log("Scrolling to header",t);const e=this.findHeader((e=>e.id==t));e&&e.scrollTo()}',
    'scrollToHeader(t){console.log("Scrolling to header",t);const e=this.headers.map((h=>h.findByID(t))).find(Boolean);if(e){e.scrollTo({behavior:"auto",block:"start"})}else{let _bh=t;try{_bh=decodeURIComponent(_bh)}catch(_){}const _el=this.documentEl?.querySelector("#"+CSS.escape(_bh.replace(/^#/,"")));if(_el){let _p=_el.closest(".callout");while(_p){_p.classList.remove("is-collapsed");const _cc=_p.querySelector(":scope > .callout-content");if(_cc)_cc.style.display="";_p=_p.parentElement?.closest(".callout")}_el.scrollIntoView({behavior:"auto",block:"center"});_el.classList.remove("blog-target-flash");void _el.offsetWidth;_el.classList.add("blog-target-flash")}}}',
  ],
  ["graph-free", "webpage.js",
    "free(){Module._free(e(this,mt)),Module._free(e(this,ft)),Module._free(e(this,bt)),Module._free(e(this,vt)),Module._FreeMemory()}",
    "free(){try{Module._free(e(this,mt)),Module._free(e(this,ft)),Module._free(e(this,bt)),Module._free(e(this,vt)),Module._FreeMemory()}catch(_){}}",
  ],
  ["graph-font", "graph-render-worker.js",
    'fontFamily:"Arial"',
    'fontFamily:\'-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif\'',
  ],
  ["graph-zoom", "graph-render-worker.js",
    "(t-4)/8-1/T/6*.9",
    "(t-3.1)/5.5-1/T/8*.7",
  ],
  ["graph-text", "graph-render-worker.js",
    "fill:invertColor(x.background,!0)",
    "fill:(x.text!=null?toHexString(x.text):invertColor(x.background,!0))",
  ],
  ["graph-hover", "graph-render-worker.js",
    "e.style.fill=invertColor(x.background,!0)",
    "e.style.fill=(x.text!=null?toHexString(x.text):invertColor(x.background,!0))",
  ],
];

// Match the affected code, not a version range. Only write after every check passed.
export function patchWebpageRuntimeScripts(siteLibDir, buildVer, version) {
  if (!version) throw Error("缺少 Webpage HTML Export 版本，请更新补丁");
  if (version !== "1.9.2") console.warn(`Webpage HTML Export ${version}，逐项检查 1.9.2 补丁兼容性`);
  const files = new Map();
  const patches = edits.map(([name, file, before, after]) => {
    const filename = path.join(siteLibDir, "scripts", file);
    return {
      name: `Webpage HTML Export ${version} / ${file} / ${name}`,
      upstream: "webpage-html-export",
      affectedVersions: "1.9.2",
      reproduce() {
        if (!files.has(filename)) files.set(filename, fs.readFileSync(filename, "utf8"));
        const source = files.get(filename);
        const hits = source.split(before).length - 1;
        if (!hits && source.includes(after)) return false;
        if (hits !== 1 || source.replace(before, "").includes(after)) {
          throw Error(`原始片段命中 ${hits} 次或已有补丁残留`);
        }
        return true;
      },
      apply() {
        files.set(filename, files.get(filename).replace(before, () => after));
      },
      verify() {
        const result = files.get(filename);
        return !result.includes(before) && result.split(after).length === 2;
      },
    };
  });
  try {
    const applied = runPatchMatrix(patches);
    for (const [filename, source] of files) {
      const result = path.basename(filename) === "webpage.js"
        ? source.replace(/\/(metadata\.json|graph-render-worker\.js)(?:\?v=\d+)?/g, `/$1?v=${buildVer}`)
        : source;
      fs.writeFileSync(filename, result);
    }
    return applied;
  } catch (error) {
    throw Error(`${error.message}。请更新补丁或确认上游已修复后移除，停止构建。`);
  }
}
