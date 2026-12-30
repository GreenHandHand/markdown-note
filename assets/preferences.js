(function () {
  const savedTheme = localStorage.getItem("theme");
  const prefersDark =
    window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const mode = savedTheme || (prefersDark ? "dark" : "light");
  document.documentElement.setAttribute("data-theme", mode);

  const validFonts = ["songti-georgia", "pingfang-georgia", "wenkai-georgia", "wenkai-maple"];
  let savedFont = localStorage.getItem("blog_font_preset") || "songti-georgia";
  if (!validFonts.includes(savedFont)) savedFont = "songti-georgia";
  document.documentElement.setAttribute("data-font", savedFont);
})();
