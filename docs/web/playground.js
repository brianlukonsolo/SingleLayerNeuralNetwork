/*
 * The live network page. It trains the whole run as soon as the settings change (a few milliseconds even for
 * 10,000 epochs), keeps every epoch, and then lets you play the run back or jump to any epoch.
 */
(function () {
  "use strict";
  var NN = window.NN;
  var $ = function (id) { return document.getElementById(id); };
  var form = $("settings"), F = form.elements;

  var DEFAULTS = { x1: 0.05, x2: 0.10, t1: 0.01, t2: 0.99, rate: 40.5, dev: 0.01, limit: 10000 };
  var FIELDS = ["x1", "x2", "t1", "t2", "rate", "dev", "limit"];
  var PRESETS = {
    book: {},
    slow: { rate: 0.5 },
    zigzag: { rate: 100, t1: 0.3, t2: 0.6 },
    stuck: { rate: 1000, t1: 0.3, t2: 0.6 },
    unreachable: { t1: 1.2, t2: 0.5, limit: 1000 }
  };
  var MAX_EPOCHS = 50000;

  var diagram = new NN.Diagram($("net"), { headers: true });
  var run = null, settings = null, cursor = 0, playing = false, frame = 0, chart = null;

  // ---------------------------------------------------------------- reading and checking the settings

  function fill(values) {
    FIELDS.forEach(function (k) { F[k].value = values[k]; });
    syncSlider();
  }

  function syncSlider() {
    var rate = parseFloat(F.rate.value);
    if (rate > 0) F.rateSlider.value = Math.log10(rate).toFixed(2);
  }

  function readSettings() {
    var v = {};
    for (var i = 0; i < FIELDS.length; i++) {
      var k = FIELDS[i], value = parseFloat(F[k].value);
      if (!isFinite(value)) return { error: "Type a number for " + F[k].closest("label").textContent.trim().toLowerCase() + "." };
      v[k] = value;
    }
    if (v.rate <= 0) return { error: "Use a learning rate above 0." };
    if (v.dev <= 0) return { error: "Use an acceptable deviation above 0." };
    if (v.limit < 1 || v.limit > MAX_EPOCHS || v.limit !== Math.floor(v.limit)) {
      return { error: "Use a whole-number epoch limit from 1 to " + NN.grouped(MAX_EPOCHS) + "." };
    }
    return {
      values: v,
      settings: {
        inputs: [v.x1, v.x2], targets: [v.t1, v.t2], weights: NN.BOOK.weights,
        hiddenBias: NN.BOOK.hiddenBias, outputBias: NN.BOOK.outputBias,
        rate: v.rate, deviation: v.dev, epochLimit: v.limit
      }
    };
  }

  function warn(text, html) {
    var box = $("warning");
    box.hidden = !text && !html;
    if (html) box.innerHTML = html; else box.textContent = text || "";
  }

  function unreachableTargets(s) {
    var bad = s.targets.filter(function (t) { return t <= 0 || t >= 1; });
    if (!bad.length) return "";
    return "A target of " + NN.short(bad[0]) + " can never be reached: a sigmoid output always lies strictly " +
      'between 0 and 1 (<a href="book/ch3.html">Chapter 3</a>), so training will stop at the epoch limit.';
  }

  // ---------------------------------------------------------------- training and the address bar

  function retrain(startAt) {
    stop();
    var read = readSettings();
    if (read.error) { warn(read.error); return; }
    settings = read.settings;
    warn("", unreachableTargets(settings));
    run = NN.train(settings);
    $("scrub").max = run.epochs;
    $("epoch-max").textContent = NN.grouped(run.epochs);
    $("status").innerHTML = outcome();
    writeAddress(read.values);
    drawChart();
    writeLog();
    show(Math.min(startAt || 0, run.epochs));
  }

  function outcome() {
    var last = run.history[run.epochs];
    if (run.success) {
      return "<b>Trained.</b> Every output is within " + NN.plain(settings.deviation) + " of its target after " +
        NN.grouped(run.epochs) + (run.epochs === 1 ? " epoch." : " epochs.");
    }
    var worst = Math.abs(last.o[0] - settings.targets[0]) >= Math.abs(last.o[1] - settings.targets[1]) ? 0 : 1;
    return "<b>Gave up</b> at the epoch limit. After " + NN.grouped(run.epochs) + " epochs, <i>o</i><sub>" + (worst + 1) +
      "</sub> is still " + NN.fixed(Math.abs(last.o[worst] - settings.targets[worst]), 4) + " from its target.";
  }

  function writeAddress(values) {
    var params = [];
    FIELDS.forEach(function (k) {
      if (values[k] !== DEFAULTS[k]) params.push(k + "=" + encodeURIComponent(values[k]));
    });
    history.replaceState(null, "", location.pathname + (params.length ? "?" + params.join("&") : ""));
  }

  function readAddress() {
    var values = Object.assign({}, DEFAULTS), epoch = 0;
    new URLSearchParams(location.search).forEach(function (value, key) {
      var number = parseFloat(value);
      if (!isFinite(number)) return;
      if (key === "epoch") epoch = Math.max(0, Math.floor(number));
      else if (FIELDS.indexOf(key) >= 0) values[key] = number;
    });
    return { values: values, epoch: epoch };
  }

  // ---------------------------------------------------------------- showing one epoch

  function show(n) {
    n = Math.max(0, Math.min(run.epochs, n | 0));  // always a real epoch of this run
    cursor = n;
    var snap = run.history[n];
    diagram.show(snap, settings);
    $("scrub").value = n;
    $("epoch-now").textContent = NN.grouped(n);
    $("go-first").disabled = $("go-prev").disabled = n === 0;
    $("go-next").disabled = $("go-last").disabled = n === run.epochs;
    moveChartCursor(n);
    writeWork(n);
    writeWeights(n);
  }

  var NAMES = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8"];
  var ROUTES = ["x1 → h1", "x2 → h1", "x1 → h2", "x2 → h2", "h1 → o1", "h2 → o1", "h1 → o2", "h2 → o2"];

  /** "h1" becomes an italic h with a small 1; "blame_o1" becomes blame with a small o1. */
  function name(text) {
    var m = /^(blame|total)_(\w)(\d)$/.exec(text);
    if (m) return m[1] + "<sub><i>" + m[2] + "</i>" + m[3] + "</sub>";
    return text.replace(/([a-zA-Z])(\d)/g, "<i>$1</i><sub>$2</sub>");
  }

  function route(i) {
    return ROUTES[i].split(" → ").map(name).join(" → ");
  }

  /** A calculation table like the book's: the last `numeric` columns hold numbers, and the last one is the result. */
  function table(head, rows, numeric) {
    var first = head.length - (numeric || 1);
    return '<div class="tw"><table class="calc"><thead><tr>' + head.map(function (h, i) {
      return "<th" + (i >= first ? ' class="num"' : "") + ">" + h + "</th>";
    }).join("") + "</tr></thead><tbody>" + rows.map(function (r) {
      return "<tr>" + r.map(function (cell, i) {
        var cls = i === r.length - 1 ? ' class="res"' : (i >= first ? ' class="num"' : "");
        return "<td" + cls + ">" + cell + "</td>";
      }).join("") + "</tr>";
    }).join("") + "</tbody></table></div>";
  }

  function heading(text, chapter) {
    return '<h3>' + text + ' <a class="chap" href="book/ch' + chapter + '.html">Chapter ' + chapter + "</a></h3>";
  }

  function writeWork(n) {
    var snap = run.history[n], w = snap.w, s = settings, x = s.inputs, t = s.targets;
    var d = NN.epoch(w, s), f = d.forward, h = f.h, o = f.o, b = d.blames, T = NN.term, X = NN.fixed;
    var P = function (v) { return NN.term(v, true); };   // a worked-out value, bracketed when negative
    var last = n === run.epochs;

    var note;
    if (last && run.success) {
      note = "Training stopped at epoch " + NN.grouped(n) + ": every output is within " + NN.plain(s.deviation) +
        " of its target, so there is no next epoch. This is the forward pass that passed the check.";
    } else if (last) {
      note = "Epoch " + NN.grouped(n) + " is the last one the epoch limit allows. This is what the next epoch would have done.";
    } else {
      note = "Starting from the weights at epoch " + NN.grouped(n) + ", with learning rate " + NN.plain(s.rate) +
        ". These are the numbers you would get by hand. Press <b>Forward one</b> to apply them.";
    }
    $("work-title").textContent = last && run.success ? "The final epoch, checked" : "Epoch " + NN.grouped(n + 1) + ", worked out";
    $("work-note").innerHTML = note;

    var html = heading("Forward pass", 4) + table(["Neuron", "Calculation", "Total", "Output"], [
      [name("h1"), T(w[0]) + " × " + T(x[0]) + " + " + T(w[1]) + " × " + T(x[1]) + " + " + T(s.hiddenBias), X(f.totals[0]), X(h[0])],
      [name("h2"), T(w[2]) + " × " + T(x[0]) + " + " + T(w[3]) + " × " + T(x[1]) + " + " + T(s.hiddenBias), X(f.totals[1]), X(h[1])],
      [name("o1"), T(w[4]) + " × " + X(h[0]) + " + " + T(w[5]) + " × " + X(h[1]) + " + " + T(s.outputBias), X(f.totals[2]), X(o[0])],
      [name("o2"), T(w[6]) + " × " + X(h[0]) + " + " + T(w[7]) + " × " + X(h[1]) + " + " + T(s.outputBias), X(f.totals[3]), X(o[1])]
    ], 2);

    html += heading("Error", 5) + '<div class="eq"><i>E</i> = 0.5 × (' + T(t[0]) + " − " + X(o[0]) + ")<sup>2</sup> + 0.5 × (" +
      T(t[1]) + " − " + X(o[1]) + ")<sup>2</sup> = <b>" + X(d.error) + "</b></div>";

    if (!(last && run.success)) {
      html += heading("Blame for the outputs", 7) + table(["Neuron", "Calculation", "Blame"], [
        [name("o1"), "(" + X(o[0]) + " − " + T(t[0]) + ") × " + X(o[0]) + " × (1 − " + X(o[0]) + ")", X(b.o1)],
        [name("o2"), "(" + X(o[1]) + " − " + T(t[1]) + ") × " + X(o[1]) + " × (1 − " + X(o[1]) + ")", X(b.o2)]
      ]);
      html += heading("Blame for the hidden neurons", 8) + table(["Neuron", "Calculation", "Blame"], [
        [name("h1"), "(" + P(b.o1) + " × " + T(w[4]) + " + " + P(b.o2) + " × " + T(w[6]) + ") × " + X(h[0]) + " × (1 − " + X(h[0]) + ")", X(b.h1)],
        [name("h2"), "(" + P(b.o1) + " × " + T(w[5]) + " + " + P(b.o2) + " × " + T(w[7]) + ") × " + X(h[1]) + " × (1 − " + X(h[1]) + ")", X(b.h2)]
      ]);
      var blameOf = [b.h1, b.h1, b.h2, b.h2, b.o1, b.o1, b.o2, b.o2];
      var incoming = [x[0], x[1], x[0], x[1], h[0], h[1], h[0], h[1]];
      var order = [4, 5, 6, 7, 0, 1, 2, 3];
      html += heading("New weights", 9) + table(["Weight", "Calculation", "New value"], order.map(function (i) {
        return [name(NAMES[i]) + ' <span class="route">' + route(i) + "</span>",
          T(w[i]) + " − " + NN.plain(s.rate) + " × " + P(blameOf[i]) + " × " + (i < 4 ? T(incoming[i]) : X(incoming[i])),
          X(d.next[i])];
      }));
    }
    $("work").innerHTML = html;
  }

  function writeWeights(n) {
    var start = run.history[0].w, now = run.history[n].w;
    var rows = NAMES.map(function (nm, i) {
      var change = now[i] - start[i];
      return "<tr><td>" + name(nm) + ' <span class="route">' + route(i) + '</span></td><td class="num">' +
        NN.fixed(start[i], 6) + '</td><td class="num">' + NN.fixed(now[i], 6) + '</td><td class="num">' +
        (change > 0 ? "+" : "") + NN.fixed(change, 6) + "</td></tr>";
    });
    $("weights").innerHTML = '<thead><tr><th>Weight</th><th class="num">Start</th><th class="num">At epoch ' +
      NN.grouped(n) + '</th><th class="num">Change</th></tr></thead><tbody>' + rows.join("") + "</tbody>";
  }

  function writeLog() {
    var N = run.epochs, picks = [];
    var step = [1, 10, 50, 100, 250, 500, 1000, 2500, 5000].filter(function (k) { return N / k <= 25; })[0] || 10000;
    for (var e = 0; e <= N; e++) {
      if (e <= 10 || e % step === 0 || e === N) picks.push(e);
    }
    $("log").innerHTML = '<thead><tr><th class="num">Epoch</th><th class="num">o1</th><th class="num">o2</th>' +
      '<th class="num">Total error</th><th class="num">Max |o−t|</th></tr></thead><tbody>' + picks.map(function (e) {
        var h = run.history[e];
        return '<tr><td class="num">' + NN.grouped(e) + '</td><td class="num">' + NN.fixed(h.o[0], 6) + '</td><td class="num">' +
          NN.fixed(h.o[1], 6) + '</td><td class="num">' + NN.scientific(h.error) + '</td><td class="num">' +
          NN.fixed(h.distance, 6) + "</td></tr>";
      }).join("") + "</tbody>";
  }

  // ---------------------------------------------------------------- the chart

  var SVG_NS = "http://www.w3.org/2000/svg";
  function node(tag, attrs, parent, text) {
    var e = document.createElementNS(SVG_NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e);
    return e;
  }

  function decadeLabel(k) {
    return k >= -4 ? String(Math.pow(10, k).toFixed(Math.max(0, -k))) : "10^" + k;
  }

  function niceStep(span) {
    var raw = span / 5, p = Math.pow(10, Math.floor(Math.log10(raw)));
    var steps = [1, 2, 5, 10].map(function (m) { return m * p; });
    return Math.max(1, steps.filter(function (s) { return s >= raw; })[0]);
  }

  function drawChart() {
    var svg = $("chart"), W = 640, H = 236, m = { l: 58, r: 14, t: 14, b: 38 };
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    var N = Math.max(run.epochs, 1);
    var values = run.history.map(function (h) { return h.distance; });
    var lowest = Math.min(settings.deviation, Math.min.apply(null, values));
    var lo = Math.max(-8, Math.floor(Math.log10(lowest * 0.95)));
    var hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max.apply(null, values))));
    var pw = W - m.l - m.r, ph = H - m.t - m.b;
    var X = function (e) { return m.l + e / N * pw; };
    var Y = function (v) { return m.t + (hi - Math.log10(Math.max(v, Math.pow(10, lo)))) / (hi - lo) * ph; };

    var grid = node("g", { "class": "grid" }, svg);
    for (var k = lo; k <= hi; k++) {
      node("line", { x1: m.l, x2: W - m.r, y1: Y(Math.pow(10, k)), y2: Y(Math.pow(10, k)) }, grid);
      node("text", { x: m.l - 8, y: Y(Math.pow(10, k)) + 4, "class": "tick y" }, svg, decadeLabel(k));
    }
    var step = niceStep(N);
    for (var e = 0; e <= N; e += step) {
      node("line", { x1: X(e), x2: X(e), y1: H - m.b, y2: H - m.b + 5, "class": "axis" }, svg);
      node("text", { x: X(e), y: H - m.b + 19, "class": "tick x" }, svg, NN.grouped(e));
    }
    node("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, "class": "axis" }, svg);
    node("text", { x: m.l + pw / 2, y: H - 3, "class": "axis-title" }, svg, "Epoch");

    var dy = Y(settings.deviation);
    node("line", { x1: m.l, x2: W - m.r, y1: dy, y2: dy, "class": "tolerance" }, svg);
    node("text", { x: m.l + 8, y: dy - 6, "class": "tolerance-label" }, svg, "acceptable deviation " + NN.plain(settings.deviation));

    var d = values.map(function (v, i) { return (i ? "L" : "M") + X(i).toFixed(1) + "," + Y(v).toFixed(1); }).join("");
    node("path", { d: d, "class": "series" }, svg);

    var cursorLine = node("line", { y1: m.t, y2: H - m.b, "class": "cursor" }, svg);
    var cursorDot = node("circle", { r: 5, "class": "cursor-dot" }, svg);
    var hoverDot = node("circle", { r: 4, "class": "hover-dot", visibility: "hidden" }, svg);
    svg.setAttribute("aria-label", "Chart of the largest distance between an output and its target over " +
      NN.grouped(run.epochs) + " epochs, falling from " + NN.fixed(values[0], 4) + " to " + NN.fixed(values[run.epochs], 4) + ".");
    chart = { X: X, Y: Y, m: m, pw: pw, N: N, values: values, cursorLine: cursorLine, cursorDot: cursorDot, hoverDot: hoverDot };
  }

  function moveChartCursor(n) {
    if (!chart) return;
    var x = chart.X(n), y = chart.Y(chart.values[n]);
    chart.cursorLine.setAttribute("x1", x); chart.cursorLine.setAttribute("x2", x);
    chart.cursorDot.setAttribute("cx", x); chart.cursorDot.setAttribute("cy", y);
  }

  function epochAt(event) {
    var svg = $("chart"), point = svg.createSVGPoint();
    point.x = event.clientX; point.y = event.clientY;
    var p = point.matrixTransform(svg.getScreenCTM().inverse());
    return Math.max(0, Math.min(run.epochs, Math.round((p.x - chart.m.l) / chart.pw * chart.N)));
  }

  $("chart").addEventListener("pointermove", function (event) {
    if (!chart) return;
    var e = epochAt(event), h = run.history[e], tip = $("chart-tip"), wrap = tip.parentNode.getBoundingClientRect();
    chart.hoverDot.setAttribute("cx", chart.X(e));
    chart.hoverDot.setAttribute("cy", chart.Y(h.distance));
    chart.hoverDot.setAttribute("visibility", "visible");
    tip.innerHTML = "<b>Epoch " + NN.grouped(e) + "</b><br>max |o−t| " + NN.fixed(h.distance, 6) +
      "<br>total error " + NN.scientific(h.error);
    tip.hidden = false;
    var left = event.clientX - wrap.left + 14;
    tip.style.left = Math.min(left, wrap.width - tip.offsetWidth - 4) + "px";
    tip.style.top = Math.max(0, event.clientY - wrap.top - tip.offsetHeight - 10) + "px";
  });
  $("chart").addEventListener("pointerleave", function () {
    $("chart-tip").hidden = true;
    if (chart) chart.hoverDot.setAttribute("visibility", "hidden");
  });
  $("chart").addEventListener("click", function (event) {
    if (!chart) return;
    stop();
    show(epochAt(event));
  });

  // ---------------------------------------------------------------- playing the run back

  function play() {
    if (cursor >= run.epochs) show(0);              // at the end, Play starts the run again
    playing = true;
    $("play").textContent = "Pause";
    var speed = Math.max(15, run.epochs / 4);      // a whole run takes about four seconds
    // The clock starts at the first frame's own timestamp. A frame's timestamp can be a little earlier than
    // performance.now() was when Play was pressed, which would make the first step negative.
    var position = cursor, previous = null;
    var tick = function (now) {
      if (!playing) return;
      if (previous !== null) position += Math.max(0, now - previous) / 1000 * speed;
      previous = now;
      var n = Math.max(0, Math.min(run.epochs, Math.floor(position)));
      if (n !== cursor) show(n);
      if (n >= run.epochs) { stop(); return; }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  }

  function stop() {
    playing = false;
    cancelAnimationFrame(frame);
    $("play").textContent = "Play";
  }

  $("play").addEventListener("click", function () { if (playing) stop(); else play(); });
  $("go-first").addEventListener("click", function () { stop(); show(0); });
  $("go-prev").addEventListener("click", function () { stop(); show(Math.max(0, cursor - 1)); });
  $("go-next").addEventListener("click", function () { stop(); show(Math.min(run.epochs, cursor + 1)); });
  $("go-last").addEventListener("click", function () { stop(); show(run.epochs); });
  $("scrub").addEventListener("input", function () { stop(); show(parseInt(this.value, 10)); });

  // ---------------------------------------------------------------- the settings form

  var pending = 0;
  form.addEventListener("input", function (event) {
    if (event.target.name === "rateSlider") {
      F.rate.value = parseFloat(Math.pow(10, parseFloat(event.target.value)).toPrecision(3));
    } else if (event.target.name === "rate") {
      syncSlider();
    }
    clearTimeout(pending);
    pending = setTimeout(function () { retrain(0); }, event.target.name === "rateSlider" ? 40 : 250);
  });
  form.addEventListener("submit", function (event) { event.preventDefault(); retrain(0); });
  form.querySelectorAll("[data-preset]").forEach(function (button) {
    button.addEventListener("click", function () {
      fill(Object.assign({}, DEFAULTS, PRESETS[button.dataset.preset]));
      retrain(0);
    });
  });

  var start = readAddress();
  fill(start.values);
  retrain(start.epoch);
})();
