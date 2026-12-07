/* Pure helpers (no DOM access), shared by app.js and checkable in Node. */
(function (root) {
  "use strict";

  var ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) { return ESC[c]; });
  }

  /* Split a snippet with «match» markers into [{text, mark}] parts. Unbalanced
     markers are dropped. The page renders these with textContent, never innerHTML. */
  function highlightParts(snippet) {
    var parts = [];
    var s = String(snippet == null ? "" : snippet);
    var re = /«([^»]*)»/g, last = 0, m;
    function plain(t) {
      t = t.replace(/[«»]/g, "");
      if (t) parts.push({ text: t, mark: false });
    }
    while ((m = re.exec(s)) !== null) {
      plain(s.slice(last, m.index));
      var inner = m[1].replace(/«/g, "");
      if (inner) parts.push({ text: inner, mark: true });
      last = m.index + m[0].length;
    }
    plain(s.slice(last));
    return parts;
  }

  /* Escape first, then turn the markers into <mark> (the HTML form of highlightParts). */
  function highlightHtml(snippet) {
    return highlightParts(snippet).map(function (p) {
      var t = escapeHtml(p.text);
      return p.mark ? "<mark>" + t + "</mark>" : t;
    }).join("");
  }

  /* If the snippet was cut from `text` (e.g. the caption), return `text` with the snippet's
     marked terms wrapped in «» so it can be shown once, whole and highlighted. Else null. */
  function markIn(text, snippet) {
    if (!text || !snippet) return null;
    var parts = highlightParts(snippet);
    var plainSnippet = parts.map(function (p) { return p.text; }).join("")
      .replace(/^(\.\.\.|…)\s*/, "").replace(/\s*(\.\.\.|…)$/, "");
    if (!plainSnippet || String(text).indexOf(plainSnippet) < 0) return null;
    var terms = parts.filter(function (p) { return p.mark; }).map(function (p) {
      return p.text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    });
    if (!terms.length) return String(text);
    var re = new RegExp("(" + terms.join("|") + ")", "gi");
    return String(text).replace(/[«»]/g, "").replace(re, "«$1»");
  }

  /* 75.4 -> "1:15", 3725 -> "1:02:05" */
  function fmtTime(sec) {
    var t = Math.max(0, Math.floor(Number(sec) || 0));
    var h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    var ss = (s < 10 ? "0" : "") + s;
    if (h > 0) return h + ":" + (m < 10 ? "0" : "") + m + ":" + ss;
    return m + ":" + ss;
  }

  function fmtRange(a, b) {
    return fmtTime(a) + "–" + fmtTime(b);
  }

  /* Elapsed seconds as "12 s", "3 min 05 s", "1 h 02 min". */
  function fmtElapsed(sec) {
    var t = Math.max(0, Math.floor(Number(sec) || 0));
    var h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    if (h > 0) return h + " h " + (m < 10 ? "0" : "") + m + " min";
    if (m > 0) return m + " min " + (s < 10 ? "0" : "") + s + " s";
    return s + " s";
  }

  var api = { escapeHtml: escapeHtml, highlightParts: highlightParts, highlightHtml: highlightHtml,
              markIn: markIn, fmtTime: fmtTime, fmtRange: fmtRange, fmtElapsed: fmtElapsed };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.VSUtil = api;
})(typeof window !== "undefined" ? window : this);
