window.MathJax = {
  tex: { inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]], processEscapes: true, processEnvironments: true },
  options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex" },
};
// Runs on every page change (navigation.instant). MathJax keeps the glyph styles of the previous page in its
// cache, so clear it first; otherwise symbols come out blank until the reader reloads.
document$.subscribe(() => {
  if (!MathJax.typesetPromise) return; // first load: MathJax typesets the page itself once it is ready
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
