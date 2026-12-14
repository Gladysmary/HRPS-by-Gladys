// Training status page: asks the server every 3 seconds until the run has finished.
(function () {
  "use strict";
  var box = document.getElementById("run-status");
  if (!box) { return; }
  var url = box.dataset.url;
  var statusText = document.getElementById("status-text");
  var detail = document.getElementById("status-detail");
  var errorBox = document.getElementById("status-error");
  var link = document.getElementById("status-link");

  function show(data) {
    statusText.textContent = data.status;
    statusText.className = "status-" + data.status;
    if (data.status === "succeeded") {
      detail.textContent = "Finished in " + data.duration_s.toFixed(1) + " s. These forecasts are now in use.";
      link.classList.remove("hidden");
    } else if (data.status === "failed") {
      detail.textContent = "";
      errorBox.firstChild.textContent = data.error || "Training failed.";
      errorBox.classList.remove("hidden");
    }
  }

  function poll() {
    fetch(url, { credentials: "same-origin", headers: { "Accept": "application/json" } })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        show(data);
        if (data.status === "queued" || data.status === "running") { setTimeout(poll, 3000); }
      })
      .catch(function () { setTimeout(poll, 5000); });
  }
  if (statusText.textContent === "queued" || statusText.textContent === "running") { setTimeout(poll, 2000); }
})();
