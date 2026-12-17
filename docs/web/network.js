/*
 * The network from the book, rewritten in JavaScript: the same 2-2-2 sigmoid network, starting weights, training
 * loop and stopping rule as the Java program (model/NeuralNetwork.java and training/Trainer.java). Every sum is
 * worked out in the same order as in the Java code, so it prints the same numbers.
 *
 * Weights are kept in one list, w[0] to w[7], for w1 to w8:
 *   w1, w2 feed h1 (from x1, x2)    w3, w4 feed h2
 *   w5, w6 feed o1 (from h1, h2)    w7, w8 feed o2
 */
(function (global) {
  "use strict";

  var BOOK = {
    inputs: [0.05, 0.10],
    targets: [0.01, 0.99],
    weights: [0.15, 0.20, 0.25, 0.30, 0.40, 0.45, 0.50, 0.55],
    hiddenBias: 0.35,
    outputBias: 0.60,
    rate: 40.5,
    deviation: 0.01,
    epochLimit: 10000
  };

  function sigmoid(z) {
    return 1.0 / (1.0 + Math.exp(-z));
  }

  /** The forward pass: each neuron's total (weights × inputs, added up, plus the bias) and output. */
  function forward(w, s) {
    var x = s.inputs;
    var totalH1 = s.hiddenBias + w[0] * x[0] + w[1] * x[1];
    var totalH2 = s.hiddenBias + w[2] * x[0] + w[3] * x[1];
    var h1 = sigmoid(totalH1), h2 = sigmoid(totalH2);
    var totalO1 = s.outputBias + w[4] * h1 + w[5] * h2;
    var totalO2 = s.outputBias + w[6] * h1 + w[7] * h2;
    return {
      totals: [totalH1, totalH2, totalO1, totalO2],
      h: [h1, h2],
      o: [sigmoid(totalO1), sigmoid(totalO2)]
    };
  }

  /** E = 0.5 × (t1 − o1)² + 0.5 × (t2 − o2)². */
  function totalError(o, t) {
    var total = 0.0;
    for (var i = 0; i < o.length; i++) {
      var difference = t[i] - o[i];
      total += 0.5 * difference * difference;
    }
    return total;
  }

  function maxDistance(o, t) {
    return Math.max(Math.abs(o[0] - t[0]), Math.abs(o[1] - t[1]));
  }

  /** True if every output is strictly within the acceptable deviation of its target. */
  function withinDeviation(o, t, deviation) {
    for (var i = 0; i < o.length; i++) {
      if (Math.abs(o[i] - t[i]) >= deviation) return false;
    }
    return true;
  }

  /**
   * One epoch of learning, with every intermediate number: the forward pass, the blames (all worked out before any
   * weight changes) and the new weights. It does not change w.
   */
  function epoch(w, s) {
    var f = forward(w, s), t = s.targets, x = s.inputs, rate = s.rate;
    var o1 = f.o[0], o2 = f.o[1], h1 = f.h[0], h2 = f.h[1];
    var blameO1 = (o1 - t[0]) * (o1 * (1.0 - o1));
    var blameO2 = (o2 - t[1]) * (o2 * (1.0 - o2));
    var blameH1 = (blameO1 * w[4] + blameO2 * w[6]) * (h1 * (1.0 - h1));
    var blameH2 = (blameO1 * w[5] + blameO2 * w[7]) * (h2 * (1.0 - h2));
    return {
      forward: f,
      error: totalError(f.o, t),
      blames: { o1: blameO1, o2: blameO2, h1: blameH1, h2: blameH2 },
      next: [
        w[0] - rate * blameH1 * x[0], w[1] - rate * blameH1 * x[1],
        w[2] - rate * blameH2 * x[0], w[3] - rate * blameH2 * x[1],
        w[4] - rate * blameO1 * h1, w[5] - rate * blameO1 * h2,
        w[6] - rate * blameO2 * h1, w[7] - rate * blameO2 * h2
      ]
    };
  }

  function snapshot(n, w, f, s) {
    return { epoch: n, w: w, h: f.h, o: f.o, totals: f.totals,
             error: totalError(f.o, s.targets), distance: maxDistance(f.o, s.targets) };
  }

  /**
   * The training loop from Trainer.java. Returns every epoch's weights and outputs (epoch 0 is the start), whether
   * training succeeded, and how many epochs it took.
   */
  function train(settings) {
    var s = settings, w = s.weights.slice(), f = forward(w, s);
    var history = [snapshot(0, w, f, s)];
    var n = 0;
    while (!withinDeviation(f.o, s.targets, s.deviation) && n < s.epochLimit) {
      n++;
      w = epoch(w, s).next;
      f = forward(w, s);
      history.push(snapshot(n, w, f, s));
    }
    return { history: history, success: withinDeviation(f.o, s.targets, s.deviation), epochs: n };
  }

  // ---------------------------------------------------------------- number formatting

  var MINUS = "−";

  /** A result as the book prints it: 7 decimal places, with a real minus sign. */
  function fixed(x, places) {
    var text = x.toFixed(places === undefined ? 7 : places);
    if (/^-0\.0*$/.test(text)) text = text.slice(1);
    return text.replace("-", MINUS);
  }

  /** A value inside a calculation: up to 7 decimal places, so 0.15 stays 0.15 and 0.1497807 keeps its digits. */
  function short(x) {
    var text = x.toFixed(7).replace(/0+$/, "");
    var decimals = text.length - text.indexOf(".") - 1;
    if (decimals < 2) text = x.toFixed(2);
    if (/^-0\.0*$/.test(text)) text = text.slice(1);
    return text.replace("-", MINUS);
  }

  /** A setting such as a learning rate, exactly as typed: 0.5, 40.5, 1000. */
  function plain(x) {
    return String(parseFloat(x.toFixed(7))).replace("-", MINUS);
  }

  /** A number inside a calculation, in brackets when negative, so "0.5 × (−0.0380982)" reads clearly. Values the
      network worked out keep all 7 decimal places, as in the book; values you typed in stay as typed. */
  function term(x, worked) {
    var text = worked ? fixed(x) : short(x);
    return text.charAt(0) === MINUS ? "(" + text + ")" : text;
  }

  /** Scientific notation as the program prints it, such as 2.9837e-01. */
  function scientific(x) {
    return x.toExponential(4).replace(/e([+-])(\d)$/, "e$10$2");
  }

  function grouped(n) {
    return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  // ---------------------------------------------------------------- the network diagram

  var SVG_NS = "http://www.w3.org/2000/svg";

  function el(name, attrs, parent, text) {
    var node = document.createElementNS(SVG_NS, name);
    for (var key in attrs) node.setAttribute(key, attrs[key]);
    if (text !== undefined) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  /** Writes a name such as h1 as an italic h with a small 1, inside an SVG text element. */
  function subscripted(text, letter, digit) {
    el("tspan", { "class": "nm" }, text, letter);
    el("tspan", { "class": "sb", dy: "0.32em" }, text, digit);
  }

  /**
   * Draws the network into an <svg> and redraws it for any epoch. Options:
   *   headers  label the columns and show the biases (the playground)
   *   compact  bigger type for small screens and the home page
   */
  function Diagram(svg, options) {
    var o = options || {};
    var top = o.headers ? 58 : 22;
    this.y = [top + 48, top + 186];
    this.x = { input: 128, hidden: 322, output: 516 };
    this.r = 27;
    this.svg = svg;
    var height = this.y[1] + 66;
    svg.setAttribute("viewBox", "0 0 644 " + height);
    svg.setAttribute("class", (svg.getAttribute("class") || "") + " net");
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    var defs = el("defs", {}, svg);
    var marker = el("marker", { id: svg.id + "-arrow", viewBox: "0 0 8 8", refX: "7", refY: "4", markerWidth: "7",
                                markerHeight: "7", orient: "auto" }, defs);
    el("path", { d: "M0,0 L8,4 L0,8 z", "class": "arrowhead" }, marker);

    if (o.headers) {
      var heads = [[this.x.input, "Inputs"], [this.x.hidden, "Hidden layer"], [this.x.output, "Output layer"]];
      for (var i = 0; i < heads.length; i++) el("text", { x: heads[i][0], y: 22, "class": "colhead" }, svg, heads[i][1]);
      this.biasText = [el("text", { x: this.x.hidden, y: 40, "class": "colsub" }, svg),
                       el("text", { x: this.x.output, y: 40, "class": "colsub" }, svg)];
      el("text", { x: 612, y: 22, "class": "colhead" }, svg, "Targets");
    }

    // the eight weights, drawn first so the neurons sit on top of them
    var Y = this.y;
    var ends = [
      [this.x.input, Y[0], this.x.hidden, Y[0]], [this.x.input, Y[1], this.x.hidden, Y[0]],
      [this.x.input, Y[0], this.x.hidden, Y[1]], [this.x.input, Y[1], this.x.hidden, Y[1]],
      [this.x.hidden, Y[0], this.x.output, Y[0]], [this.x.hidden, Y[1], this.x.output, Y[0]],
      [this.x.hidden, Y[0], this.x.output, Y[1]], [this.x.hidden, Y[1], this.x.output, Y[1]]
    ];
    var edgeLayer = el("g", {}, svg), labelLayer = el("g", {}, svg);
    this.edges = ends.map(function (e) {
      return el("line", { x1: e[0], y1: e[1], x2: e[2], y2: e[3], "class": "edge" }, edgeLayer);
    });
    this.weightText = ends.map(function (e, i) {
      var t = 0.27, x = e[0] + (e[2] - e[0]) * t, y = e[1] + (e[3] - e[1]) * t;
      var straight = e[1] === e[3];
      var text = el("text", { x: x, y: straight ? y - 9 : y + 4, "class": "wlabel" }, labelLayer);
      subscripted(text, "w", String(i + 1));
      text.value = el("tspan", { dy: "-0.32em", "class": "wv" }, text);
      return text;
    });

    // inputs on the left, targets on the right
    this.inputText = [];
    this.targetText = [];
    this.gapText = [];
    for (var row = 0; row < 2; row++) {
      this.inputText.push(el("text", { x: 52, y: Y[row] + 5, "class": "io in" }, svg));
      el("line", { x1: 70, y1: Y[row], x2: this.x.input - this.r - 6, y2: Y[row], "class": "feed",
                   "marker-end": "url(#" + svg.id + "-arrow)" }, svg);
      el("line", { x1: this.x.output + this.r + 6, y1: Y[row], x2: 586, y2: Y[row], "class": "feed",
                   "marker-end": "url(#" + svg.id + "-arrow)" }, svg);
      this.targetText.push(el("text", { x: 594, y: Y[row] + 5, "class": "io tg" }, svg));
      this.gapText.push(el("text", { x: this.x.output, y: Y[row] + this.r + 34, "class": "gap" }, svg));
    }

    // the six neurons
    var layers = [["input", "x"], ["hidden", "h"], ["output", "o"]];
    this.rings = [];
    this.valueText = {};
    for (var l = 0; l < layers.length; l++) {
      for (var n = 0; n < 2; n++) {
        var cx = this.x[layers[l][0]], cy = Y[n];
        if (layers[l][0] === "output") {
          this.rings.push(el("circle", { cx: cx, cy: cy, r: this.r + 5, "class": "ring" }, svg));
        }
        el("circle", { cx: cx, cy: cy, r: this.r, "class": "node " + layers[l][0] }, svg);
        var name = el("text", { x: cx - 2, y: cy + 6, "class": "nname " + layers[l][0] }, svg);
        subscripted(name, layers[l][1], String(n + 1));
        if (layers[l][0] !== "input") {
          this.valueText[layers[l][1] + n] = el("text", { x: cx, y: cy + this.r + 17, "class": "nvalue" }, svg);
        }
      }
    }
  }

  /** Shows the network at one epoch of a run. */
  Diagram.prototype.show = function (snap, settings) {
    for (var i = 0; i < 8; i++) {
      var w = snap.w[i];
      this.edges[i].setAttribute("class", "edge" + (w < 0 ? " neg" : ""));
      this.edges[i].setAttribute("stroke-width", Math.min(6.5, 1 + 1.5 * Math.sqrt(Math.abs(w))).toFixed(2));
      this.weightText[i].value.textContent = " " + fixed(w, 3);
    }
    for (var row = 0; row < 2; row++) {
      this.inputText[row].textContent = short(settings.inputs[row]);
      this.targetText[row].textContent = short(settings.targets[row]);
      this.valueText["h" + row].textContent = fixed(snap.h[row], 4);
      this.valueText["o" + row].textContent = fixed(snap.o[row], 4);
      var gap = Math.abs(snap.o[row] - settings.targets[row]);
      var hit = gap < settings.deviation;
      this.rings[row].setAttribute("class", "ring" + (hit ? " hit" : ""));
      this.gapText[row].textContent = hit ? "on target" : "off by " + fixed(gap, 4);
      this.gapText[row].setAttribute("class", "gap" + (hit ? " hit" : ""));
    }
    if (this.biasText) {
      this.biasText[0].textContent = "bias " + short(settings.hiddenBias);
      this.biasText[1].textContent = "bias " + short(settings.outputBias);
    }
    this.svg.setAttribute("aria-label", "The network at epoch " + snap.epoch + ": outputs " + fixed(snap.o[0], 4) +
      " and " + fixed(snap.o[1], 4) + " for targets " + short(settings.targets[0]) + " and " +
      short(settings.targets[1]) + ".");
  };

  global.NN = {
    BOOK: BOOK, sigmoid: sigmoid, forward: forward, epoch: epoch, train: train, totalError: totalError,
    fixed: fixed, short: short, plain: plain, term: term, scientific: scientific, grouped: grouped, Diagram: Diagram
  };
})(typeof window !== "undefined" ? window : globalThis);
