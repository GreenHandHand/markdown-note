export function esc(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

const normal = (text) => String(text ?? "").normalize("NFKC").toLowerCase().replace(/\s+/g, "");

export function rank(post, query) {
  const q = normal(query);
  if (!q) return 0;
  if (normal(post.title) === q) return 5;
  const fields = [[post.title], [post.category, ...(post.tags || [])], post.headings || [], [post.summary]];
  const i = fields.findIndex((values) => values.some((value) => normal(value).includes(q)));
  return i < 0 ? -1 : fields.length - i;
}

export function results(posts, query) {
  return (posts || [])
    .map((post) => ({ post, score: rank(post, query) }))
    .filter((item) => item.score >= 0)
    .sort((a, b) => b.score - a.score)
    .map((item) => item.post);
}

export function compareTopicPosts(a, b) {
  const ao = a.order ?? Infinity;
  const bo = b.order ?? Infinity;
  return (a.series || "").localeCompare(b.series || "", "zh-CN") ||
    (ao === bo ? 0 : ao - bo) ||
    a.date.localeCompare(b.date) || a.title.localeCompare(b.title, "zh-CN");
}
