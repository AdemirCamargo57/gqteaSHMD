/* gqteashmd manual: draw the TeX in .math-inline and .math-display with KaTeX
   (docs/vendor/katex/). Without JavaScript, or if KaTeX fails to load, the TeX source stays. */
(function () {
  "use strict";
  if (!window.katex) return;
  var nodes = document.querySelectorAll(".math-inline, .math-display");
  for (var i = 0; i < nodes.length; i++) {
    var el = nodes[i];
    var tex = el.textContent;
    try {
      window.katex.render(tex, el, {
        displayMode: el.classList.contains("math-display"),
        throwOnError: false,
        output: "htmlAndMathml"
      });
      el.classList.add("math-rendered");
      el.setAttribute("data-tex", tex);
    } catch (e) {
      /* keep the TeX source */
    }
  }
})();
