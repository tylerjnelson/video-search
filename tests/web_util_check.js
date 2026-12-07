// Checks the pure helpers in src/videosearch/web/util.js. Run: node tests/web_util_check.js
const assert = require("assert");
const path = require("path");
const U = require(path.join(__dirname, "..", "src", "videosearch", "web", "util.js"));

assert.strictEqual(U.escapeHtml('<b a="1">&\'</b>'), "&lt;b a=&quot;1&quot;&gt;&amp;&#39;&lt;/b&gt;");
assert.strictEqual(U.highlightHtml("say «hello» <b>now</b>"), "say <mark>hello</mark> &lt;b&gt;now&lt;/b&gt;");
assert.strictEqual(U.highlightHtml("«<img src=x onerror=1>»"), "<mark>&lt;img src=x onerror=1&gt;</mark>");
assert.strictEqual(U.highlightHtml("stray « and » marks"), "stray  and  marks");
assert.strictEqual(U.highlightHtml(null), "");
assert.deepStrictEqual(U.highlightParts("a «b» c"),
  [{ text: "a ", mark: false }, { text: "b", mark: true }, { text: " c", mark: false }]);
assert.strictEqual(U.fmtTime(0), "0:00");
assert.strictEqual(U.fmtTime(75.9), "1:15");
assert.strictEqual(U.fmtTime(3725), "1:02:05");
assert.strictEqual(U.fmtTime(-3), "0:00");
assert.strictEqual(U.fmtTime("x"), "0:00");
assert.strictEqual(U.fmtRange(4, 9), "0:04–0:09");
assert.strictEqual(U.fmtElapsed(7), "7 s");
assert.strictEqual(U.fmtElapsed(185), "3 min 05 s");
assert.strictEqual(U.fmtElapsed(3720), "1 h 02 min");
console.log("ok");
