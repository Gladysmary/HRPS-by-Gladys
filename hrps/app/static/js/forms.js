// Small helpers used on every page. Kept in a file (no inline scripts) because the
// Content-Security-Policy only allows scripts from this server.
(function () {
  "use strict";
  // Filter forms submit as soon as a selection changes (the button still works without JS).
  document.querySelectorAll("form.auto-submit select").forEach(function (sel) {
    sel.addEventListener("change", function () {
      // when the dataset changes, the old series may not exist in the new dataset
      if (sel.name === "dataset") {
        var series = sel.form.querySelector("select[name=series]");
        if (series) { series.value = ""; series.disabled = true; }
      }
      sel.form.submit();
    });
  });
})();
