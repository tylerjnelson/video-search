/* Video search page. Plain JS, no build step. All text from the API (file names,
   transcripts, OCR, captions) is untrusted: it is only ever put into the page with
   textContent or setAttribute, never innerHTML. */
(function () {
  "use strict";

  var U = window.VSUtil;
  var $ = function (id) { return document.getElementById(id); };

  // ------------------------------------------------------------------ helpers

  /* h("div", {class: "x", onclick: fn}, child, "text", ...) */
  function h(tag, attrs) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v == null || v === false) return;
        if (k.slice(0, 2) === "on") el.addEventListener(k.slice(2), v);
        else if (k === "text") el.textContent = v;
        else el.setAttribute(k, v === true ? "" : v);
      });
    }
    function add(c) {
      if (c == null || c === false) return;
      if (Array.isArray(c)) { c.forEach(add); return; }
      el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    for (var i = 2; i < arguments.length; i++) add(arguments[i]);
    return el;
  }

  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }

  function errorText(body, status) {
    var d = body && body.detail;
    if (Array.isArray(d)) {
      return d.map(function (e) { return (e && e.msg) || JSON.stringify(e); }).join("; ");
    }
    if (typeof d === "string") return d;
    return "HTTP " + status;
  }

  /* Fetch JSON; throws Error(message) with .status on failure. */
  function api(path, opts) {
    return fetch(path, opts).then(function (r) {
      return r.json().catch(function () { return null; }).then(function (body) {
        if (!r.ok) {
          var e = new Error(errorText(body, r.status));
          e.status = r.status;
          throw e;
        }
        return body;
      });
    }, function () {
      throw new Error("the service is not reachable");
    });
  }

  function post(path, body) {
    var opts = { method: "POST" };
    if (body !== undefined) {
      opts.headers = { "Content-Type": "application/json" };
      opts.body = JSON.stringify(body);
    }
    return api(path, opts);
  }

  function setMsg(el, text, kind) {
    el.textContent = text || "";
    el.className = "msg" + (kind ? " " + kind : "");
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).catch(function () { return legacyCopy(text); });
    }
    return legacyCopy(text);
  }

  function legacyCopy(text) {
    return new Promise(function (resolve, reject) {
      var ta = h("textarea", { "aria-hidden": "true", style: "position:fixed;left:-9999px;top:0" });
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      if (ok) resolve(); else reject(new Error("copy is not allowed here"));
    });
  }

  // ------------------------------------------------------------------ action buttons

  /* Open / Open at / Show in Explorer / Copy path, with one inline status line. */
  function makeActions(o) {
    var msg = h("p", { class: "msg", role: "status" });
    function run(label, fn) {
      setMsg(msg, label + "…");
      fn().then(function (okText) { setMsg(msg, okText, "ok"); },
                function (e) { setMsg(msg, e.message, "err"); });
    }
    var buttons = [];
    buttons.push(h("button", { type: "button", onclick: function () {
      run("Opening", function () {
        return post("/api/open/" + o.videoId).then(function () { return "Opened in the default player."; });
      });
    } }, "Open"));
    if (o.clipId != null) {
      buttons.push(h("button", { type: "button", onclick: function () {
        run("Opening in VLC", function () {
          return post("/api/open_at/" + o.clipId + "?t=" + encodeURIComponent(o.start))
            .then(function () { return "Opened at " + U.fmtTime(o.start) + "."; });
        });
      } }, "Open at " + U.fmtTime(o.start)));
    }
    buttons.push(h("button", { type: "button", onclick: function () {
      run("Opening Explorer", function () {
        return post("/api/explorer/" + o.videoId).then(function () { return "Shown in Explorer."; });
      });
    } }, "Show in Explorer"));
    buttons.push(h("button", { type: "button", onclick: function () {
      run("Copying", function () {
        return api("/api/path/" + o.videoId).then(function (p) {
          var text = p.windows_path || p.path;
          return copyText(text).then(function () {
            return (p.exists ? "Path copied." : "Path copied (the file is no longer there).");
          });
        });
      });
    } }, "Copy path"));
    (o.extraButtons || []).forEach(function (b) { buttons.push(b); });
    var box = h("div", null, h("div", { class: "actions" }, buttons), msg);
    if (o.extraPanel) box.appendChild(o.extraPanel);
    return box;
  }

  // ------------------------------------------------------------------ preview

  var PREVIEW_VOLUME = 0.4;
  var FACTOR_NAMES = { vector: "picture match", keyword: "words", subject: "subject",
    tag: "your tag", notes: "your notes", confirmed: "you confirmed", action: "action", names: "name" };
  var activePreview = null;   // only one preview plays at a time

  function makePreview(r, startAt, label) {
    var box = h("div", { class: "media" });
    var thumbBtn = h("button", { type: "button", class: "thumb-btn",
      "aria-label": "Play preview of " + r.file_name + " at " + U.fmtTime(startAt) });
    if (r.thumbnail) {
      var img = h("img", { src: r.thumbnail, alt: "", loading: "lazy" });
      img.addEventListener("error", function () {
        clear(thumbBtn);
        thumbBtn.appendChild(h("div", { class: "noimg" }, "no thumbnail"));
      });
      thumbBtn.appendChild(img);
    } else {
      thumbBtn.appendChild(h("div", { class: "noimg" }, "no thumbnail"));
    }
    thumbBtn.appendChild(h("span", { class: "play", "aria-hidden": "true" }, "▶ " + (label || U.fmtTime(startAt))));
    box.appendChild(thumbBtn);

    var st = { video: null, pinned: false, timer: null, closeBtn: null, note: null };

    function stop() {
      clearTimeout(st.timer);
      if (st.video) { st.video.pause(); st.video.removeAttribute("src"); st.video.load(); st.video.remove(); }
      if (st.closeBtn) st.closeBtn.remove();
      if (st.note) st.note.remove();
      st.video = st.closeBtn = st.note = null;
      st.pinned = false;
      thumbBtn.hidden = false;
      if (activePreview === api_) activePreview = null;
    }

    function fail() {
      if (!st.video || st.note) return;
      st.note = h("div", { class: "pv-msg", role: "status" }, "Preview not available — use Open.");
      box.appendChild(st.note);
    }

    function pin() {
      st.pinned = true;
      st.video.controls = true;
      st.video.muted = false;
      var p = st.video.play();
      if (p && p.catch) p.catch(function () {});
      if (!st.closeBtn) {
        st.closeBtn = h("button", { type: "button", class: "close", "aria-label": "Close preview",
          style: "position:absolute;top:.3rem;right:.3rem", onclick: stop }, "×");
        box.appendChild(st.closeBtn);
      }
    }

    function begin(t, pinned) {
      if (activePreview && activePreview !== api_) activePreview.stop();
      activePreview = api_;
      if (!st.video) {
        var v = h("video", { preload: "auto", playsinline: true });
        v.muted = true;          // hover previews are silent; pinning unmutes
        v.volume = PREVIEW_VOLUME;
        v.addEventListener("error", fail);
        v.addEventListener("loadedmetadata", function () { if (v.videoWidth === 0) fail(); });
        v.addEventListener("click", function () { if (!st.pinned) pin(); });
        v.src = r.video_url + "#t=" + t;
        st.video = v;
        thumbBtn.hidden = true;
        box.insertBefore(v, box.firstChild);
        var p = v.play();
        if (p && p.catch) p.catch(function () {});
      } else {
        st.video.currentTime = t;
        var q = st.video.play();
        if (q && q.catch) q.catch(function () {});
      }
      if (pinned) pin();
    }

    var api_ = {
      stop: stop,
      seek: function (t) { begin(t, true); },
    };

    thumbBtn.addEventListener("click", function () { begin(startAt, true); });
    box.addEventListener("mouseenter", function () {
      if (st.video || !window.matchMedia("(hover: hover)").matches) return;
      st.timer = setTimeout(function () { begin(startAt, false); }, 300);
    });
    box.addEventListener("mouseleave", function () {
      clearTimeout(st.timer);
      if (st.video && !st.pinned) stop();
    });
    return { el: box, seek: api_.seek };
  }

  // ------------------------------------------------------------------ manual tags and notes

  var NOTES_MAX = 1000;
  var NOTES_SHOWN = 200;

  /* The user's own text for one video: tag chips and a notes line (`view`), a button for the
     action row (`button`, "Add text" or "Edit text") and an inline editor panel (`panel`) that
     the button opens. Save sends the tags and the notes through the API (two PUTs); the saved,
     normalised values come back and the card is updated without re-running the search.
     Ctrl+Enter saves, Escape cancels. */
  function makeTextEditor(videoId, initialTags, initialNotes) {
    var tags = (initialTags || []).slice();
    var notes = initialNotes || "";
    var view = h("div", { class: "own-text" });
    var panel = h("div", { class: "text-editor" });
    var button = h("button", { type: "button", class: "text-edit-btn",
      title: "Write your own tags and notes for this video; search uses them",
      onclick: function () { if (panel.hidden) openPanel(); else closePanel(); } });
    panel.hidden = true;

    function show() {
      clear(view);
      if (tags.length) {
        var chips = h("p", { class: "manual-tags" });
        tags.forEach(function (t) { chips.appendChild(h("span", { class: "manual-tag", title: "Tag you added" }, t)); });
        view.appendChild(chips);
      }
      if (notes) {
        var cut = notes.length > NOTES_SHOWN ? notes.slice(0, NOTES_SHOWN).replace(/\s+\S*$/, "") + "\u2026" : notes;
        view.appendChild(h("p", { class: "manual-notes muted small", title: notes }, "Your notes: " + cut));
      }
      button.textContent = (tags.length || notes) ? "\u270E Edit text" : "\u270E Add text";
    }

    function closePanel() {
      panel.hidden = true;
      clear(panel);
      button.focus();
    }

    function openPanel() {
      clear(panel);
      panel.hidden = false;
      var msg = h("span", { class: "msg", role: "status" });
      var tagInput = h("input", { type: "text", class: "tag-input", value: tags.join(", "),
        placeholder: "tags, comma-separated: a song title, a nickname", "aria-label": "Tags (comma-separated)",
        maxlength: "1000" });
      var noteInput = h("textarea", { class: "notes-input", rows: "4", maxlength: String(NOTES_MAX),
        placeholder: "Describe the video in your own words: who, what, the song, where it is from...",
        "aria-label": "Notes" });
      noteInput.value = notes;
      var count = h("span", { class: "muted small notes-count" });
      function updateCount() { count.textContent = noteInput.value.length + " / " + NOTES_MAX; }
      noteInput.addEventListener("input", updateCount);
      updateCount();
      var saving = false;
      var saveBtn = h("button", { type: "button", class: "primary" }, "Save");
      var cancelBtn = h("button", { type: "button" }, "Cancel");

      function save() {
        if (saving) return;
        saving = true;
        [tagInput, noteInput, saveBtn, cancelBtn].forEach(function (e) { e.disabled = true; });
        setMsg(msg, "Saving\u2026");
        var put = function (what, body) {
          return api("/api/videos/" + videoId + "/" + what, { method: "PUT",
            headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        };
        put("tags", { tags: tagInput.value }).then(function (d) {
          tags = d.tags || [];
          return put("notes", { notes: noteInput.value });
        }).then(function (d) {
          notes = d.notes || "";
          show();
          closePanel();
        }, function (e) {
          saving = false;
          [tagInput, noteInput, saveBtn, cancelBtn].forEach(function (x) { x.disabled = false; });
          show();   // tags may have been saved before the notes failed
          setMsg(msg, "Could not save: " + e.message, "err");
        });
      }
      function onKey(ev) {
        if (ev.key === "Escape") { ev.preventDefault(); if (!saving) closePanel(); }
        else if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); save(); }
        else if (ev.key === "Enter" && ev.target === tagInput) { ev.preventDefault(); save(); }
      }
      tagInput.addEventListener("keydown", onKey);
      noteInput.addEventListener("keydown", onKey);
      saveBtn.addEventListener("click", save);
      cancelBtn.addEventListener("click", function () { if (!saving) closePanel(); });

      panel.appendChild(h("label", { class: "field" }, h("span", { class: "small" }, "Tags"), tagInput));
      panel.appendChild(h("label", { class: "field" }, h("span", { class: "small" }, "Notes"), noteInput, count));
      panel.appendChild(h("div", { class: "text-editor-actions" }, saveBtn, cancelBtn,
        h("span", { class: "muted small" }, "Ctrl+Enter saves, Esc cancels"), msg));
      tagInput.focus();
    }

    show();
    return { view: view, button: button, panel: panel };
  }

  // ------------------------------------------------------------------ confirmed queries

  /* The "this is the video I wanted" check on a result card. On saves the search query (and the
     clip shown) as confirmed for the video, off removes it; the button flips without re-running
     the search. The tooltip lists the video's saved queries. */
  function makeConfirmButton(r, query) {
    var on = !!r.confirmed;
    var saved = (r.confirmed_queries || []).slice();
    var btn = h("button", { type: "button", class: "confirm-btn" });
    var count = h("span", { class: "confirm-count" });
    btn.appendChild(h("span", { class: "confirm-mark", "aria-hidden": "true" }, "\u2713"));
    btn.appendChild(count);

    function norm(t) { return String(t).toLowerCase().split(/\s+/).filter(Boolean).join(" "); }

    function paint() {
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      btn.setAttribute("aria-label", "This is the video I wanted");
      btn.classList.toggle("on", on);
      count.textContent = saved.length ? String(saved.length) : "";
      btn.title = (on ? "Saved for this search. Click to undo." : "This is the video I wanted: remember it for this search.") +
        (saved.length ? "\nSaved searches: " + saved.join("; ") : "");
    }

    btn.addEventListener("click", function () {
      if (btn.disabled || !query) return;
      btn.disabled = true;
      var path = "/api/videos/" + r.video_id + "/confirm";
      var req = on
        ? api(path, { method: "DELETE", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: query }) })
        : post(path, { query: query, clip_id: r.clip_id });
      req.then(function (d) {
        saved = (d.queries || []).map(function (q) { return q.query; });
        on = saved.some(function (q) { return norm(q) === norm(query); });
        btn.disabled = false;
        paint();
      }, function (e) {
        btn.disabled = false;
        btn.title = "Could not save: " + e.message;
      });
    });
    paint();
    return btn;
  }

  // ------------------------------------------------------------------ results

  function highlightEl(tag, cls, text) {
    var el = h(tag, { class: cls });
    U.highlightParts(text).forEach(function (p) {
      el.appendChild(p.mark ? h("mark", null, p.text) : document.createTextNode(p.text));
    });
    return el;
  }

  /* The retrievers that found result r, strongest contribution first. Weights and the RRF
     constant come from the server (fusion = {weights, rrf_k}). */
  function factorsOf(r, query, fusion) {
    var weights = fusion.weights || {}, k = fusion.rrf_k || 60, ranks = r.ranks || {};
    var q = String(query || "").toLowerCase();
    var out = [];
    Object.keys(FACTOR_NAMES).forEach(function (key) {
      var rank = ranks[key];
      if (rank == null || weights[key] == null) return;
      var part = weights[key] / (k + rank);
      var pct = r.score > 0 ? Math.round(100 * part / r.score) : 0;
      var name = FACTOR_NAMES[key], label = name;
      var detail = name + " ";
      if (key === "vector" && r.similarity != null) detail += Number(r.similarity).toFixed(2) + " ";
      detail += "(rank " + rank + ") " + pct + "%";
      if (key === "subject") {
        var hit = (r.subjects || []).filter(function (s) { return q.indexOf(String(s).toLowerCase()) >= 0; })[0];
        if (hit) label = "subject: " + hit;
      }
      out.push({ part: part, label: label, detail: detail });
    });
    out.sort(function (a, b) { return b.part - a.part; });
    return out;
  }

  function renderResult(r, query, topScore, fusion) {
    var preview = makePreview(r, r.start);
    var title = h("div", { class: "title" },
      h("span", { class: "fname" }, r.file_name),
      h("span", { class: "time" }, U.fmtRange(r.start, r.end)),
      makeConfirmButton(r, query));

    var meta = h("div", { class: "meta" });
    if (r.speech_lang) meta.appendChild(h("span", { class: "badge", title: "Speech language" }, "speech: " + r.speech_lang));
    if (r.text_lang) meta.appendChild(h("span", { class: "badge", title: "On-screen text language" }, "text: " + r.text_lang));
    if (r.has_duplicates) {
      var names = (r.duplicates || []).map(function (d) { return d.file_name || d.windows_path || d.path; }).join(", ");
      meta.appendChild(h("span", { class: "badge badge-dup", title: "Exact copies: " + names },
        "Duplicate ×" + (r.duplicates || []).length));
    }
    var near = r.possible_duplicates || [];
    if (near.length) {
      meta.appendChild(h("span", { class: "badge badge-near",
        title: "Looks like a re-encoded or edited copy of: " + near.map(function (d) {
          return (d.file_name || d.windows_path || d.path) + " (similarity " + Number(d.score).toFixed(2) + ")";
        }).join(", ") }, "Possible duplicate" + (near.length > 1 ? " ×" + near.length : "")));
    }
    var f = factorsOf(r, query, fusion || {});
    var overall = topScore > 0 ? Math.round(100 * r.score / topScore) : 0;
    if (f.length) {
      meta.appendChild(h("span", { class: "found-by", title: "Which searches found this video" },
        "found by " + f.map(function (x) { return x.label; }).join(", ")));
    }
    meta.appendChild(h("span", { class: "score", title: f.length
      ? f.map(function (x) { return x.detail; }).join(" \u00b7 ")
      : "Overall score relative to the top result" }, "score " + overall));

    var body = h("div", { class: "body" }, title, meta);
    // A snippet cut from the caption would repeat it: show the caption once, highlighted.
    var captionMarked = U.markIn(r.caption, r.snippet);
    if (captionMarked != null) {
      body.appendChild(highlightEl("p", "caption", captionMarked));
    } else {
      if (r.caption) body.appendChild(h("p", { class: "caption" }, r.caption));
      if (r.snippet) body.appendChild(highlightEl("p", "snippet", r.snippet));
    }
    if (r.sound_notes) body.appendChild(h("p", { class: "sound-notes muted small", title: "Sound notes" }, "\uD83D\uDD0A " + r.sound_notes));
    if (r.translation) body.appendChild(h("p", { class: "translation muted small" }, "English: " + r.translation));
    if (r.subjects && r.subjects.length) {
      var tags = h("p", { class: "subject-tags" });
      r.subjects.forEach(function (t) { tags.appendChild(h("span", { class: "subject-tag" }, t)); });
      body.appendChild(tags);
    }
    if (r.actions && r.actions.length) {
      var acts = h("p", { class: "action-tags" });
      r.actions.forEach(function (t) { acts.appendChild(h("span", { class: "action-tag" }, t)); });
      body.appendChild(acts);
    }
    if (r.names && r.names.length) {
      var named = h("p", { class: "name-tags", title: "Recognised names" });
      var seen = {};
      r.names.forEach(function (t) {
        var key = String(t).toLowerCase();
        if (seen[key]) return;
        seen[key] = true;
        named.appendChild(h("span", { class: "name-tag" }, t));
      });
      body.appendChild(named);
    }
    var own = makeTextEditor(r.video_id, r.tags, r.notes);
    body.appendChild(own.view);

    var more = r.more_matches || [];
    if (r.more_total > 0 || more.length) {
      var total = Math.max(r.more_total || 0, more.length);
      var list = h("ul");
      more.forEach(function (m) {
        list.appendChild(h("li", null,
          h("button", { type: "button", class: "link", onclick: function () { preview.seek(m.start); } },
            U.fmtRange(m.start, m.end)),
          h("button", { type: "button", onclick: function (ev) {
            var out = ev.target.parentNode.querySelector(".msg");
            setMsg(out, "Opening in VLC…");
            post("/api/open_at/" + m.clip_id + "?t=" + encodeURIComponent(m.start)).then(
              function () { setMsg(out, "Opened.", "ok"); },
              function (e) { setMsg(out, e.message, "err"); });
          } }, "Open at " + U.fmtTime(m.start)),
          h("span", { class: "msg", role: "status" })));
      });
      var summary = "+" + total + " more match" + (total === 1 ? "" : "es") + " in this video";
      body.appendChild(h("details", { class: "more" }, h("summary", null, summary), list));
    }

    body.appendChild(makeActions({ videoId: r.video_id, clipId: r.clip_id, start: r.start,
      extraButtons: [own.button], extraPanel: own.panel }));
    return h("article", { class: "result" }, preview.el, body);
  }

  // ------------------------------------------------------------------ search

  var lastKey = null;
  var searchSeq = 0;

  function currentParams() {
    var p = new URLSearchParams(location.search);
    return { q: p.get("q") || "", lang: p.get("lang") || "", n: p.get("n") || "20", all: p.get("all") === "1" };
  }

  // Re-run the current search with the relevance cutoff off (or back on).
  function setAll(on) {
    var p = new URLSearchParams(location.search);
    if (on) p.set("all", "1"); else p.delete("all");
    var qs = p.toString();
    history.pushState(null, "", location.pathname + (qs ? "?" + qs : ""));
    runSearch(false);
  }

  function syncForm(p) {
    $("q").value = p.q;
    if (p.lang && !Array.prototype.some.call($("lang").options, function (o) { return o.value === p.lang; })) {
      $("lang").appendChild(h("option", { value: p.lang }, p.lang));
    }
    $("lang").value = p.lang;
    $("count").value = ["10", "20", "50"].indexOf(p.n) >= 0 ? p.n : "20";
  }

  function runSearch(force) {
    var p = currentParams();
    var key = [p.q, p.lang, p.n, p.all].join("\u0000");
    if (!force && key === lastKey) return;
    lastKey = key;
    var info = $("search-info"), out = $("results");
    if (!p.q.trim()) {
      searchSeq++;
      info.textContent = "";
      clear(out);
      return;
    }
    var seq = ++searchSeq;
    info.textContent = "Searching…";
    var qs = new URLSearchParams({ q: p.q, n: p.n });
    if (p.lang) qs.set("lang", p.lang);
    if (p.all) qs.set("all", "1");
    api("/api/search?" + qs.toString()).then(function (data) {
      if (seq !== searchSeq) return;
      if (activePreview) activePreview.stop();
      clear(out);
      var res = data.results || [];
      info.textContent = res.length
        ? res.length + " video" + (res.length === 1 ? "" : "s") + " · " +
          Math.round((data.timings_ms && data.timings_ms.total) || 0) + " ms (" + data.device + ")"
        : (p.all || !data.hidden ? "No matches." : "No good matches.");
      var topScore = res.reduce(function (m, r) { return Math.max(m, r.score || 0); }, 0);
      var fusion = { weights: data.weights, rrf_k: data.rrf_k };
      res.forEach(function (r) { out.appendChild(renderResult(r, data.query, topScore, fusion)); });
      if (!p.all && data.hidden) {
        out.appendChild(h("p", { class: "empty" },
          res.length ? "Weaker matches are hidden. " : "Nothing matched well. ",
          h("a", { href: "#", class: "weaker", onclick: function (ev) { ev.preventDefault(); setAll(true); } },
            "Show weaker matches")));
      } else if (p.all && res.length) {
        out.appendChild(h("p", { class: "empty" }, "Showing weaker matches too. ",
          h("a", { href: "#", class: "weaker", onclick: function (ev) { ev.preventDefault(); setAll(false); } },
            "Hide them")));
      }
    }, function (e) {
      if (seq !== searchSeq) return;
      clear(out);
      info.textContent = "Search failed: " + e.message;
    });
  }

  function submitSearch(ev) {
    ev.preventDefault();
    var p = new URLSearchParams();
    var q = $("q").value.trim();
    if (q) p.set("q", q);
    if ($("lang").value) p.set("lang", $("lang").value);
    if ($("count").value !== "20") p.set("n", $("count").value);
    var qs = p.toString();
    history.pushState(null, "", location.pathname + (qs ? "?" + qs : ""));
    lastKey = null;
    route();
  }

  function loadLanguages() {
    return api("/api/languages").then(function (d) {
      var sel = $("lang"), keep = sel.value || currentParams().lang;
      clear(sel);
      sel.appendChild(h("option", { value: "" }, "All languages"));
      (d.languages || []).forEach(function (l) {
        sel.appendChild(h("option", { value: l.lang }, l.lang + " (" + l.videos + ")"));
      });
      syncForm(Object.assign(currentParams(), { lang: keep }));
    }, function () { /* the filter stays at "All languages" */ });
  }

  // ------------------------------------------------------------------ manage

  function fmtSize(n) {
    if (n == null) return "";
    if (n >= 1073741824) return (n / 1073741824).toFixed(2) + " GB";
    if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
    return Math.max(1, Math.round(n / 1024)) + " KB";
  }

  function videoInfo(v) {
    var bits = [];
    if (v.duration != null) bits.push(U.fmtTime(v.duration));
    if (v.width && v.height) bits.push(v.width + "×" + v.height);
    if (v.size != null) bits.push(fmtSize(v.size));
    return bits.join(" · ");
  }

  /* One file as a card, shared by the possible duplicates, the exact duplicates and the
     deleted lists. A present file gets the same hover/click preview as a search result and the
     Open / Show in Explorer / Copy path actions; a missing one only its (static) thumbnail.
     o.badges: [{text, cls}], o.note: extra node, o.actions: node replacing the file actions. */
  function renderFileCard(v, o) {
    o = o || {};
    var gone = !!v.missing || !!o.gone;
    var media;
    if (gone) {
      media = h("div", { class: "media" }, v.thumbnail
        ? h("img", { src: v.thumbnail, alt: "", loading: "lazy" })
        : h("div", { class: "noimg" }, "no thumbnail"));
    } else {
      media = makePreview(v, 0).el;
    }
    var title = h("div", null, h("strong", null, v.file_name));
    (o.badges || []).forEach(function (b) {
      title.appendChild(document.createTextNode(" "));
      title.appendChild(h("span", { class: "badge" + (b.cls ? " " + b.cls : "") }, b.text));
    });
    var own = makeTextEditor(v.video_id, v.tags, v.notes);
    var actions = o.actions, editRow = null;
    if (!actions && !gone) {
      actions = makeActions({ videoId: v.video_id, extraButtons: [own.button], extraPanel: own.panel });
    } else {
      // No file actions here (a missing file, or custom buttons): the edit button gets its own row.
      if (!actions) {
        actions = h("p", { class: "muted small" }, "File not found. Run Rescan library after moving or restoring it.");
      }
      editRow = h("div", null, h("div", { class: "actions" }, own.button), own.panel);
    }
    return h("div", { class: "dupitem nearitem filecard" }, media, title,
      h("div", { class: "muted small" }, videoInfo(v)),
      v.sound_notes ? h("p", { class: "sound-notes muted small", title: "Sound notes" }, "\uD83D\uDD0A " + v.sound_notes) : null,
      h("div", { class: "pathline" }, v.windows_path || v.path), own.view, editRow,
      o.note, actions);
  }

  function renderNearPair(p, box, refresh) {
    var msg = h("p", { class: "msg", role: "status" });
    var card = h("div", { class: "dupgroup nearpair" },
      h("h3", null, "Similarity " + Number(p.score).toFixed(3)));
    var row = h("div", { class: "nearrow" });
    p.videos.forEach(function (v) { row.appendChild(renderFileCard(v, null)); });
    card.appendChild(row);
    card.appendChild(h("div", { class: "actions" },
      h("button", { type: "button", onclick: function () {
        setMsg(msg, "Saving…");
        post("/api/neardup/" + p.id + "/dismiss").then(function () { refresh(); },
          function (e) { setMsg(msg, "Could not dismiss: " + e.message, "err"); });
      } }, "Not a duplicate")));
    card.appendChild(msg);
    box.appendChild(card);
  }

  function resetList(box) {
    if (activePreview) activePreview.stop();
    clear(box);
  }

  function loadNearDuplicates() {
    var box = $("near-list");
    return api("/api/neardup").then(function (d) {
      resetList(box);
      if (!d.pairs.length) {
        box.appendChild(h("p", { class: "empty" }, "No possible duplicates" +
          (d.dismissed ? " (" + d.dismissed + " dismissed)." : ".")));
        return;
      }
      d.pairs.forEach(function (p) { renderNearPair(p, box, loadNearDuplicates); });
    }, function (e) {
      clear(box);
      box.appendChild(h("p", { class: "msg err" }, "Could not load possible duplicates: " + e.message));
    });
  }

  function loadExactDuplicates() {
    var box = $("dup-list");
    return api("/api/duplicates").then(function (d) {
      resetList(box);
      if (!d.groups.length) { box.appendChild(h("p", { class: "empty" }, "No duplicates recorded.")); return; }
      d.groups.forEach(function (g) {
        var grp = h("div", { class: "dupgroup" },
          h("h3", null, g.original.file_name + " — " + (g.copies.length + 1) + " files"));
        var row = h("div", { class: "nearrow" });
        [{ f: g.original, label: "original" }].concat(g.copies.map(function (c) { return { f: c, label: "copy" }; }))
          .forEach(function (it) {
            row.appendChild(renderFileCard(it.f, { badges: [{ text: it.label }]
              .concat(it.f.missing ? [{ text: "missing", cls: "badge-dup" }] : []) }));
          });
        grp.appendChild(row);
        box.appendChild(grp);
      });
    }, function (e) {
      clear(box);
      box.appendChild(h("p", { class: "msg err" }, "Could not load duplicates: " + e.message));
    });
  }

  function renderMissingItem(v, refresh) {
    var msg = h("p", { class: "msg", role: "status" });
    var actions = h("div", null, h("div", { class: "actions" },
      h("button", { type: "button", onclick: function () {
        setMsg(msg, "Forgetting…");
        post("/api/missing/" + v.video_id + "/forget").then(function () { refresh(); },
          function (e) { setMsg(msg, "Could not forget: " + e.message, "err"); });
      } }, "Forget")), msg);
    var note = h("div", { class: "muted small" }, "Added " + (fmtDate(v.ingested_at) || "unknown"));
    return renderFileCard(v, { gone: true, actions: actions, note: note, badges: [
      { text: v.kind === "duplicate" ? "exact duplicate record" : "original",
        cls: v.kind === "duplicate" ? "badge-dup" : "" }] });
  }

  function loadMissing() {
    var box = $("missing-list"), bar = $("missing-bar");
    return api("/api/missing").then(function (d) {
      resetList(box);
      clear(bar);
      if (!d.videos.length) { box.appendChild(h("p", { class: "empty" }, "Nothing was lost.")); return; }
      var msg = h("p", { class: "msg", role: "status" });
      bar.appendChild(h("div", { class: "actions" },
        h("button", { type: "button", onclick: function () {
          if (!window.confirm("Forget all " + d.videos.length + " missing video(s)? Their index entries and " +
                              "thumbnails are removed; no video file is touched.")) return;
          setMsg(msg, "Forgetting…");
          post("/api/missing/forget_all").then(function (r) {
            loadMissing().then(function () {
              if (r.skipped) setMsg($("missing-msg"), r.skipped + " kept: a copy is still in the library. Run Rescan library.", "err");
            });
            loadStatus();
          }, function (e) { setMsg(msg, "Could not forget: " + e.message, "err"); });
        } }, "Forget all (" + d.videos.length + ")")));
      bar.appendChild(msg);
      var row = h("div", { class: "nearrow" });
      d.videos.forEach(function (v) {
        row.appendChild(renderMissingItem(v, function () { loadMissing(); loadStatus(); }));
      });
      box.appendChild(row);
    }, function (e) {
      clear(box);
      box.appendChild(h("p", { class: "msg err" }, "Could not load deleted files: " + e.message));
    });
  }

  function renderFailedItem(f) {
    var msg = h("p", { class: "msg", role: "status" });
    var title = h("div", null, h("strong", null, f.file_name));
    var when = fmtDate(f.failed_at);
    var info = (f.stage ? "Failed at " + f.stage : "Failed") + (when ? " · " + when : "");
    var buttons = [
      h("button", { type: "button", onclick: function () {
        setMsg(msg, "Opening Explorer…");
        post("/api/failed/" + f.id + "/explorer").then(function () { setMsg(msg, "Shown in Explorer.", "ok"); },
          function (e) { setMsg(msg, e.message, "err"); });
      } }, "Show in Explorer"),
      h("button", { type: "button", onclick: function () {
        copyText(f.windows_path || f.path).then(function () { setMsg(msg, "Path copied.", "ok"); },
          function (e) { setMsg(msg, e.message, "err"); });
      } }, "Copy path")];
    var card = h("div", { class: "dupitem nearitem filecard" }, title,
      h("div", { class: "muted small" }, info),
      h("div", null, f.reason),
      h("div", { class: "pathline" }, f.windows_path || f.path));
    if (f.log) {
      card.appendChild(h("details", null, h("summary", null, "Details"), h("pre", { class: "small" }, f.log)));
    }
    card.appendChild(h("div", null, h("div", { class: "actions" }, buttons), msg));
    return card;
  }

  function loadFailed() {
    var box = $("failed-list");
    return api("/api/failed").then(function (d) {
      clear(box);
      $("failed-head").textContent = "Failed to ingest" + (d.count ? " (" + d.count + ")" : "");
      if (!d.files.length) { box.appendChild(h("p", { class: "empty" }, "No failed files")); return; }
      var row = h("div", { class: "nearrow" });
      d.files.forEach(function (f) { row.appendChild(renderFailedItem(f)); });
      box.appendChild(row);
    }, function (e) {
      clear(box);
      box.appendChild(h("p", { class: "msg err" }, "Could not load failed files: " + e.message));
    });
  }

  function loadGroupMoves() {
    var box = $("moves-list");
    return api("/api/groups/moves?limit=50").then(function (d) {
      clear(box);
      if (!d.moves.length) {
        box.appendChild(h("p", { class: "empty" }, d.enabled ? "No moves yet." : "Automatic grouping is turned off."));
        return;
      }
      var tbody = h("tbody");
      d.moves.forEach(function (m) {
        tbody.appendChild(h("tr", null,
          h("td", null, fmtDate(m.moved_at)),
          h("td", { class: "pathline" }, m.windows_path),
          h("td", null, (m.from_folder || "(library folder)") + " → " + m.to_folder),
          h("td", null, m.reason)));
      });
      box.appendChild(h("table", null,
        h("thead", null, h("tr", null, h("th", null, "When"), h("th", null, "File"),
                           h("th", null, "Folder"), h("th", null, "Why"))), tbody));
    }, function (e) {
      clear(box);
      box.appendChild(h("p", { class: "msg err" }, "Could not load group moves: " + e.message));
    });
  }

  function loadManage() {
    loadNearDuplicates();
    loadExactDuplicates();
    loadMissing().then(function () {
      if (location.hash === "#deleted") $("deleted-head").scrollIntoView();
    });
    loadFailed();
    loadGroupMoves();
  }

  // ------------------------------------------------------------------ ingest panel

  var state = { running: false, external: false, outOfDate: null };

  function statsList(rows) {
    var dl = h("dl", { class: "stats" });
    rows.forEach(function (r) { dl.appendChild(h("dt", null, r[0])); dl.appendChild(h("dd", null, r[1] instanceof Node ? r[1] : String(r[1]))); });
    return dl;
  }

  function renderStatus(s) {
    var ib = s.inbox, lib = s.library, old = s.out_of_date;
    var inbox = $("inbox-stats"), libEl = $("library-stats");
    clear(inbox); clear(libEl);
    inbox.appendChild(statsList([
      ["Ready to ingest", ib.ready], ["Still copying or downloading", ib.waiting], ["In _failed", ib.failed]]));
    libEl.appendChild(statsList([
      ["Videos", lib.videos], ["Duplicates", lib.duplicates], ["Failed", lib.failed],
      ["Missing files", lib.missing ? h("a", { href: "#deleted" }, String(lib.missing)) : 0], ["Possible duplicates", lib.possible_duplicates],
      ["Clips", lib.clips], ["Searchable clips", lib.searchable_clips],
      ["Out of date: translations", old.translate.videos + " videos"],
      ["Out of date: audio", old.audio.videos + " videos"],
      ["Out of date: captions", old.caption.videos + " videos"],
      ["Out of date: embeddings", old.embed.videos + " videos, " + old.embed.clips + " clips"],
      ["Query model", (s.model.loaded ? "loaded" : "not loaded") + " (" + s.model.device + ")"]]));
    state.outOfDate = old;
    state.external = !!(s.job && s.job.external);
    $("btn-upgrade").textContent = "Upgrade library (" + old.videos + " out of date)";
    $("btn-backfill-audio").textContent = "Back-fill audio (" + old.audio.videos + ")";
    $("btn-backfill-caption").textContent = "Back-fill captions (" + old.caption.videos + ")";
    $("btn-backfill-embed").textContent = "Back-fill embeddings (" + old.embed.videos + ")";
    updateControls();
  }

  function updateControls() {
    var busy = state.running || state.external;
    ["btn-ingest", "btn-upgrade", "btn-rescan", "btn-neardup", "btn-regroup", "btn-backfill-audio", "btn-backfill-caption", "btn-backfill-embed"]
      .forEach(function (id) { $(id).disabled = busy; });
    $("job-badge").hidden = !busy;
    $("job-badge").textContent = state.running ? "running" : "busy";
  }

  var jobUI = null;

  function renderJob(cur) {
    var box = $("job-box");
    var job = cur.job;
    state.running = !!cur.running;
    var show = state.running || state.external;
    box.hidden = !show;
    if (!show) { updateControls(); return; }
    if (!jobUI) {
      jobUI = {
        title: h("div", { class: "job-line" }),
        bar: h("progress", { max: "1", value: "0" }),
        stage: h("div", { class: "job-line" }),
        file: h("div", { class: "job-line muted" }),
        stop: h("button", { type: "button", onclick: function () {
          jobUI.stop.disabled = true;
          post("/api/jobs/stop").then(function () { tick(); }, function (e) {
            setMsg($("ingest-msg"), "Stop failed: " + e.message, "err");
          });
        } }, "Stop"),
      };
      box.appendChild(h("h3", null, "Job in progress"));
      [jobUI.title, jobUI.bar, jobUI.stage, jobUI.file, jobUI.stop].forEach(function (e) { box.appendChild(e); });
    }
    if (!state.running) {
      jobUI.title.textContent = "A job started from the command line is running. Controls are locked until it ends.";
      jobUI.bar.hidden = jobUI.stage.hidden = jobUI.file.hidden = jobUI.stop.hidden = true;
      updateControls();
      return;
    }
    jobUI.bar.hidden = jobUI.stage.hidden = jobUI.file.hidden = jobUI.stop.hidden = false;
    var elapsed = (Date.now() - Date.parse(job.started)) / 1000;
    jobUI.title.textContent = job.kind + " · elapsed " + U.fmtElapsed(elapsed) +
      (job.until ? " · stops at " + new Date(job.until).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "");
    if (job.files_total > 0) { jobUI.bar.max = job.files_total; jobUI.bar.value = job.files_done; }
    else { jobUI.bar.removeAttribute("value"); }
    jobUI.stage.textContent = (job.stage ? "Stage: " + job.stage : "Starting…") +
      (job.files_total > 0 ? " · " + job.files_done + " / " + job.files_total + " files" : "");
    jobUI.file.textContent = job.current_file ? "Current: " + job.current_file : "";
    jobUI.stop.disabled = !!job.stopping;
    jobUI.stop.textContent = job.stopping ? "Stopping after the current file…" : "Stop";
    updateControls();
  }

  // Top bar: Pause stops the job where its progress is saved and unloads every model;
  // Resume starts the paused job again.
  var KIND_NAMES = { ingest: "ingest", upgrade: "upgrade", rescan: "rescan", neardup: "duplicate check",
                     regroup: "regroup" };

  function kindName(k) { return KIND_NAMES[k] || "back-fill " + k; }

  function renderPower(cur) {
    var job = cur.job, paused = cur.paused, msg = $("power-msg");
    var pausing = cur.running && job && job.pausing;
    $("btn-pause").disabled = !!pausing || state.external;
    $("btn-pause").textContent = pausing ? "Pausing…" : "Pause";
    $("btn-resume").hidden = !paused || !!cur.running;
    $("btn-resume").disabled = state.external;
    if (paused) $("btn-resume").textContent = "Resume " + kindName(paused.kind);
    if (pausing) {
      msg.textContent = "Finishing the current step of " + (job.current_file || "the current file") + "…";
    } else if (paused && !cur.running) {
      msg.textContent = "Paused " + fmtDate(paused.paused_at) +
        (paused.stage && paused.files_total ? " at " + paused.stage + " " + paused.files_done + "/" + paused.files_total : "");
    } else if (msg.getAttribute("data-flash") && Date.now() < +msg.getAttribute("data-flash")) {
      // keep a short-lived message
    } else {
      msg.textContent = "";
    }
  }

  function flashPower(text) {
    var msg = $("power-msg");
    msg.textContent = text;
    msg.setAttribute("data-flash", String(Date.now() + 6000));
  }

  function pauseAll() {
    $("btn-pause").disabled = true;
    post("/api/pause").then(function (r) {
      if (!r.pausing) flashPower("Nothing running. Models unloaded.");
      tick();
      if (!r.pausing) loadStatus();
    }, function (e) {
      flashPower("Pause failed: " + e.message);
      tick();
    });
  }

  function resumePaused() {
    $("btn-resume").disabled = true;
    post("/api/resume").then(function (r) {
      flashPower("Resumed " + kindName(r.job.kind) + ".");
      tick();
    }, function (e) {
      flashPower("Could not resume: " + e.message);
      tick();
    });
  }

  function fmtCounts(c) {
    if (!c) return "";
    return Object.keys(c).filter(function (k) { return c[k] !== null && c[k] !== 0 && c[k] !== ""; })
      .map(function (k) { return k.replace(/_/g, " ") + ": " + c[k]; }).join(", ");
  }

  function fmtDate(iso) {
    var d = iso ? new Date(iso) : null;
    return d && !isNaN(d) ? d.toLocaleString([], { dateStyle: "short", timeStyle: "short" }) : "";
  }

  function loadJobList() {
    var box = $("job-list");
    api("/api/jobs?limit=15").then(function (d) {
      clear(box);
      if (!d.jobs.length) { box.appendChild(h("p", { class: "empty" }, "No jobs yet.")); return; }
      var tbody = h("tbody");
      d.jobs.forEach(function (j) {
        tbody.appendChild(h("tr", null,
          h("td", null, "#" + j.id), h("td", null, j.kind),
          h("td", null, fmtDate(j.started_at)),
          h("td", { class: "st-" + j.status }, j.status),
          h("td", null, fmtCounts(j.counts) + (j.error ? (j.counts ? " · " : "") + j.error : ""))));
      });
      box.appendChild(h("table", null,
        h("thead", null, h("tr", null, h("th", null, "Job"), h("th", null, "Kind"), h("th", null, "Started"),
                           h("th", null, "Status"), h("th", null, "Result"))), tbody));
    }, function (e) {
      clear(box);
      box.appendChild(h("p", { class: "msg err" }, "Could not load jobs: " + e.message));
    });
  }

  function startJob(path, body) {
    var msg = $("ingest-msg");
    setMsg(msg, "Starting…");
    post(path, body).then(function (r) {
      setMsg(msg, "Started " + r.job.kind + ".", "ok");
      tick();
    }, function (e) {
      if (e.status === 409) setMsg(msg, "Busy: " + e.message + ". Wait for it to finish (or stop it) and try again.", "err");
      else setMsg(msg, "Could not start: " + e.message, "err");
      tick();
    });
  }

  function jobOptions() {
    var o = {};
    var lim = $("opt-limit").value.trim();
    if (lim !== "") o.limit = parseInt(lim, 10);
    if ($("opt-until").value) o.until = $("opt-until").value;
    return o;
  }

  // ------------------------------------------------------------------ polling

  var prevRunning = null, lastStatusAt = 0, pollTimer = null;

  function renderRescan(job) {
    var box = $("rescan-result");
    clear(box);
    if (!job || job.kind !== "rescan") { box.hidden = true; return; }
    box.hidden = false;
    box.appendChild(h("h3", null, "Rescan result"));
    if (job.status !== "done" || !job.counts) {
      box.appendChild(h("p", { class: "msg err" }, "Rescan " + job.status + (job.error ? ": " + job.error : "")));
      return;
    }
    var c = job.counts, rep = job.report || {};
    box.appendChild(statsList([
      ["Checked", c.checked], ["Unchanged", c.unchanged], ["Moved or renamed", c.rematched],
      ["Missing", c.missing], ["Restored", c.restored], ["New duplicates", c.new_duplicates],
      ["Unindexed", c.unindexed], ["Files read for hashing", c.hashed],
      ["Skipped (changed too recently)", c.skipped_recent], ["Time", c.seconds + " s"]]));
    function list(title, items, fmt) {
      if (!items || !items.length) return;
      box.appendChild(h("h4", null, title));
      var ul = h("ul", { class: "pathlist" });
      items.forEach(function (it) { ul.appendChild(h("li", { class: "pathline" }, fmt(it))); });
      box.appendChild(ul);
    }
    list("Moved or renamed", rep.moved, function (m) { return m.from + " → " + m.to; });
    list("Missing", rep.missing, function (p) { return p; });
    list("New duplicates", rep.new_duplicates, function (p) { return p; });
    list("Unindexed (move them to the inbox to ingest them)", rep.unindexed, function (p) { return p; });
  }

  function renderRegroup(job) {
    var box = $("regroup-result");
    clear(box);
    if (!job || job.kind !== "regroup") { box.hidden = true; return; }
    box.hidden = false;
    box.appendChild(h("h3", null, "Regroup result"));
    if (job.status !== "done" || !job.counts) {
      box.appendChild(h("p", { class: "msg err" }, "Regroup " + job.status + (job.error ? ": " + job.error : "")));
      return;
    }
    var c = job.counts, rep = job.report || {};
    box.appendChild(statsList([
      ["Videos looked at", c.videos], ["Files moved", c.moved], ["New groups", c.new_groups],
      ["Splits", c.splits], ["Folders renamed", c.renamed], ["Moved to unsorted", c.to_unsorted], ["Copies that followed", c.copies_moved],
      ["Empty folders removed", c.removed_folders], ["Failed (retried next run)", c.failed],
      ["Time", c.seconds + " s"]]));
    function list(title, items, fmt) {
      if (!items || !items.length) return;
      box.appendChild(h("h4", null, title));
      var ul = h("ul", { class: "pathlist" });
      items.forEach(function (it) { ul.appendChild(h("li", { class: "pathline" }, fmt(it))); });
      box.appendChild(ul);
    }
    list("New groups", rep.new_groups, function (g) { return g.name + " (" + g.size + " videos)"; });
    list("Renamed folders", rep.renames, function (g) { return g.from + " → " + g.to + " (" + g.size + " videos)"; });
    list("Splits", rep.splits, function (g) { return g.from + " → " + g.to + " (" + g.size + " videos)"; });
    list("Moved", rep.moves, function (m) { return m.path + "  (" + m.reason + ")"; });
    list("Failed", rep.failed, function (x) { return x; });
  }

  function onJobFinished() {
    api("/api/jobs/current").then(function (cur) { renderRescan(cur.job); renderRegroup(cur.job); }, function () {});
    loadGroupMoves();
    loadJobList();
    loadLanguages();
    runSearch(true);
    loadStatus(true);
  }

  function loadStatus() {
    lastStatusAt = Date.now();
    return api("/api/status").then(renderStatus, function () {});
  }

  function tick() {
    clearTimeout(pollTimer);
    var delay = 4000;
    api("/api/jobs/current").then(function (cur) {
      renderJob(cur);
      renderPower(cur);
      var finished = prevRunning === true && !cur.running;
      prevRunning = !!cur.running;
      if (finished) onJobFinished();
      var statusEvery = currentTab() === "ingest" ? 3000 : 10000;
      if (!finished && Date.now() - lastStatusAt > statusEvery) loadStatus();
      delay = document.hidden ? 15000 : (cur.running ? 1500 : 4000);
    }).catch(function () { delay = 6000; }).then(function () {
      pollTimer = setTimeout(tick, delay);
    });
  }

  // ------------------------------------------------------------------ browse

  /* Every library video as a grid of preview squares (the same preview as a search result:
     hover plays silently, a click plays with sound and controls), one section per group folder. */
  function renderBrowse(d) {
    var out = $("browse-list");
    clear(out);
    var groupsList = d.groups || [];
    $("browse-info").textContent = d.count
      ? d.count + " video" + (d.count === 1 ? "" : "s") + " in " + groupsList.length +
        " group" + (groupsList.length === 1 ? "" : "s")
      : "The library is empty.";
    groupsList.forEach(function (g) {
      var grid = h("div", { class: "browse-grid" });
      g.videos.forEach(function (v) {
        var pv = makePreview(v, 0, v.duration ? U.fmtTime(v.duration) : "");
        grid.appendChild(h("div", { class: "tile" }, pv.el,
          h("div", { class: "tile-name", title: v.file_name }, v.file_name)));
      });
      out.appendChild(h("section", { class: "browse-group" },
        h("h3", null, g.folder || "Unsorted", " ",
          h("span", { class: "muted small" }, "(" + g.videos.length + ")")),
        grid));
    });
  }

  function loadBrowse() {
    $("browse-info").textContent = "Loading…";
    return api("/api/browse").then(function (d) {
      if (activePreview) activePreview.stop();
      renderBrowse(d);
    }, function (e) { $("browse-info").textContent = e.message; });
  }

  // ------------------------------------------------------------------ tabs and routing

  function currentTab() {
    var t = location.hash.replace(/^#/, "");
    if (t === "duplicates" || t === "deleted") return "manage";   // older links
    return t === "manage" || t === "ingest" || t === "browse" ? t : "search";
  }

  var shownTab = null;

  function route() {
    var tab = currentTab();
    if (tab !== shownTab && activePreview) activePreview.stop();
    shownTab = tab;
    document.body.classList.toggle("wide", tab === "browse");
    ["search", "browse", "manage", "ingest"].forEach(function (t) {
      $("view-" + t).hidden = t !== tab;
      $("tab-" + t).setAttribute("aria-selected", t === tab ? "true" : "false");
    });
    if (tab === "search") { syncForm(currentParams()); runSearch(false); }
    else if (tab === "manage") loadManage();
    else if (tab === "browse") loadBrowse();
    else { loadStatus(); loadJobList(); }
  }

  function init() {
    document.querySelectorAll("[data-tab]").forEach(function (b) {
      b.addEventListener("click", function () {
        var t = b.getAttribute("data-tab");
        if (t === "search") {
          if (location.hash) history.pushState(null, "", location.pathname + location.search);
          route();
        } else if (location.hash !== "#" + t) {
          location.hash = t;   // fires hashchange
        }
      });
    });
    window.addEventListener("hashchange", route);
    window.addEventListener("popstate", route);
    $("search-form").addEventListener("submit", submitSearch);
    $("lang").addEventListener("change", function () { if ($("q").value.trim()) $("search-form").requestSubmit(); });
    $("count").addEventListener("change", function () { if ($("q").value.trim()) $("search-form").requestSubmit(); });

    $("ingest-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      startJob("/api/ingest", jobOptions());
    });
    $("btn-upgrade").addEventListener("click", function () { startJob("/api/upgrade", jobOptions()); });
    $("btn-regroup").addEventListener("click", function () { startJob("/api/regroup", {}); });
    $("btn-rescan").addEventListener("click", function () { startJob("/api/rescan", {}); });
    $("btn-neardup").addEventListener("click", function () { startJob("/api/neardup", {}); });
    ["btn-backfill-audio", "btn-backfill-caption", "btn-backfill-embed"].forEach(function (id) {
      $(id).addEventListener("click", function () {
        var o = jobOptions();
        o.stage = $(id).getAttribute("data-stage");
        startJob("/api/backfill", o);
      });
    });
    $("btn-pause").addEventListener("click", pauseAll);
    $("btn-resume").addEventListener("click", resumePaused);
    document.addEventListener("visibilitychange", function () { if (!document.hidden) tick(); });

    loadLanguages().then(function () { route(); });
    tick();
  }

  init();
})();
