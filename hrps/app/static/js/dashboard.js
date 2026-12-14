// Dashboard charts (Chart.js, loaded from this server). The data comes from /api/chart,
// which applies the same role and department checks as the page.
(function () {
  "use strict";
  var canvas = document.getElementById("forecast-chart");
  if (!canvas || typeof Chart === "undefined") { return; }
  var highlight = canvas.dataset.highlight;

  function money(v, currency) {
    var sign = currency === "USD" ? "$" : "₦";
    if (v === null || v === undefined) { return ""; }
    var a = Math.abs(v);
    if (a >= 1e9) { return sign + (v / 1e9).toFixed(2) + "bn"; }
    if (a >= 1e6) { return sign + (v / 1e6).toFixed(1) + "m"; }
    if (a >= 1e3) { return sign + (v / 1e3).toFixed(0) + "k"; }
    return sign + v.toFixed(0);
  }

  fetch(canvas.dataset.url, { credentials: "same-origin", headers: { "Accept": "application/json" } })
    .then(function (r) { return r.json(); })
    .then(function (d) {
      if (!d.labels || !d.labels.length) { return; }
      // red points on the actual line for months with an alert (bigger for the one clicked)
      var alertPoints = d.labels.map(function (label, i) {
        return d.alerts.indexOf(label) >= 0 ? d.actual[i] : null;
      });
      var radius = d.labels.map(function (label) { return label === highlight ? 9 : 5; });
      new Chart(canvas, {
        type: "line",
        data: {
          labels: d.labels,
          datasets: [
            { label: "80% range", data: d.upper, borderWidth: 0, pointRadius: 0,
              backgroundColor: "rgba(37, 99, 235, 0.15)", fill: "+1", spanGaps: false },
            { label: "80% range (low)", data: d.lower, borderWidth: 0, pointRadius: 0, fill: false },
            { label: "Actual revenue", data: d.actual, borderColor: "#111827", backgroundColor: "#111827",
              borderWidth: 2, pointRadius: 0, tension: 0 },
            { label: "Forecast", data: d.forecast, borderColor: "#2563eb", backgroundColor: "#2563eb",
              borderWidth: 2, borderDash: [6, 4], pointRadius: 2, tension: 0 },
            { label: "Alert", data: alertPoints, type: "scatter", pointRadius: radius,
              pointBackgroundColor: "#dc2626", pointBorderColor: "#7f1d1d", showLine: false }
          ]
        },
        options: {
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: {
            legend: { labels: { filter: function (item) { return item.text !== "80% range (low)"; } } },
            tooltip: { callbacks: { label: function (c) {
              if (c.raw === null) { return null; }
              var name = c.datasetIndex === 0 ? "80% range (high)" : c.dataset.label;
              return name + ": " + money(c.raw, d.currency);
            } } }
          },
          scales: { y: { ticks: { callback: function (v) { return money(v, d.currency); } } } }
        }
      });

      var shareCanvas = document.getElementById("share-chart");
      if (shareCanvas && d.shares) {
        new Chart(shareCanvas, {
          type: "bar",
          data: {
            labels: d.shares.map(function (s) { return s.department; }),
            datasets: [{ label: "Share of next 12 months (%)", backgroundColor: "#2563eb",
                         data: d.shares.map(function (s) { return Math.round(s.share * 10) / 10; }) }]
          },
          options: {
            indexAxis: "y", maintainAspectRatio: false,
            plugins: { legend: { display: false }, tooltip: { callbacks: { label: function (c) {
              var s = d.shares[c.dataIndex];
              return s.share.toFixed(1) + "% (" + money(s.value, d.currency) + ")";
            } } } },
            scales: { x: { ticks: { callback: function (v) { return v + "%"; } } } }
          }
        });
      }
    });
})();
