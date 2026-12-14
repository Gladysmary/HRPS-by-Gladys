// Print button on the print view (no inline onclick, because of the Content-Security-Policy).
(function () {
  "use strict";
  var b = document.getElementById("print-button");
  if (b) { b.addEventListener("click", function () { window.print(); }); }
})();
