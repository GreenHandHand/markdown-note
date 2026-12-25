const HTML_ENTITIES = {
  "&amp;": "&",
  "&lt;": "<",
  "&gt;": ">",
  "&quot;": '"',
  "&#39;": "'",
  "&#x27;": "'",
  "&nbsp;": " ",
};

export function unescapeHtml(str) {
  return String(str ?? "").replace(
    /&(?:amp|lt|gt|quot|nbsp|#39|#x27|#(\d+)|#x([\da-fA-F]+));/g,
    (full, dec, hex) => {
      if (dec) return String.fromCodePoint(Number(dec));
      if (hex) return String.fromCodePoint(parseInt(hex, 16));
      return HTML_ENTITIES[full] ?? full;
    },
  );
}

