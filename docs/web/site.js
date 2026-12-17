/* Shared by every page: the light/dark switch, the contents menu on small screens, the sigmoid calculator in
   Chapter 3 and the network that trains on the home page. */
(function () {
  "use strict";
  var root = document.documentElement;

  document.addEventListener("DOMContentLoaded", function () {
    // ---------------------------------------------------------------- light and dark
    var themeButton = document.querySelector(".bar-theme");
    function labelTheme() {
      themeButton.textContent = root.dataset.theme === "dark" ? "Light mode" : "Dark mode";
    }
    themeButton.addEventListener("click", function () {
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* private browsing: not remembered */ }
      labelTheme();
    });
    labelTheme();

    // ---------------------------------------------------------------- the contents menu
    var menu = document.querySelector(".bar-menu"), side = document.getElementById("sidebar");
    var scrim = document.querySelector(".scrim");
    if (menu && side) {
      var setOpen = function (open) {
        document.body.classList.toggle("nav-open", open);
        menu.setAttribute("aria-expanded", String(open));
        scrim.hidden = !open;
        if (open) side.querySelector("a").focus();
      };
      menu.addEventListener("click", function () { setOpen(!document.body.classList.contains("nav-open")); });
      scrim.addEventListener("click", function () { setOpen(false); });
      document.addEventListener("keydown", function (event) {
        if (event.key === "Escape" && document.body.classList.contains("nav-open")) { setOpen(false); menu.focus(); }
      });
      var current = side.querySelector('[aria-current="page"]');
      if (current) side.scrollTop = current.offsetTop - side.clientHeight / 2;
    }

    // ---------------------------------------------------------------- the sigmoid calculator (Chapter 3)
    var calculator = document.querySelector("[data-sigmoid]");
    if (calculator && window.NN) {
      var NN = window.NN, input = calculator.querySelector("input"), rows = calculator.querySelector("[data-rows]");
      var row = function (step, calculation, result) {
        return "<tr><td>" + step + "</td><td>" + calculation + '</td><td class="res">' + result + "</td></tr>";
      };
      var work = function () {
        var z = parseFloat(input.value);
        if (!isFinite(z)) {
          rows.innerHTML = '<tr><td colspan="3">Type a number to see the three steps.</td></tr>';
          return;
        }
        var power = Math.exp(-z), bottom = 1 + power;
        if (!isFinite(power)) {
          rows.innerHTML = '<tr><td colspan="3"><i>e</i><sup>' + NN.short(-z) + "</sup> is too big for a calculator to show, " +
            "so the answer is practically 0.</td></tr>";
          return;
        }
        rows.innerHTML =
          row("1. Power of <i>e</i>", "<i>e</i><sup>" + NN.short(-z) + "</sup>", NN.fixed(power)) +
          row("2. Add 1", "1 + " + NN.fixed(power), NN.fixed(bottom)) +
          row("3. Divide 1 by it", "1 ÷ " + NN.fixed(bottom), NN.fixed(1 / bottom));
      };
      calculator.hidden = false;
      input.addEventListener("input", work);
      work();
    }

    // ---------------------------------------------------------------- the network on the home page
    var heroSvg = document.getElementById("hero-net");
    if (heroSvg && window.NN) {
      var book = window.NN.BOOK, run = window.NN.train(book), diagram = new window.NN.Diagram(heroSvg, {});
      var caption = document.getElementById("hero-caption"), replay = document.getElementById("hero-replay");
      document.querySelector(".hero-fallback").hidden = true;
      heroSvg.removeAttribute("hidden");           // an <svg> has no hidden property, only the attribute
      caption.hidden = false;

      var showEpoch = function (n) {
        diagram.show(run.history[n], book);
        caption.textContent = n === run.epochs
          ? "Trained in " + run.epochs + " epochs: both outputs are now within 0.01 of their targets."
          : "Epoch " + n + ": learning to turn the inputs 0.05 and 0.10 into the targets 0.01 and 0.99.";
      };
      var train = function () {
        replay.parentNode.hidden = true;
        var started = null, duration = 4500;
        var tick = function (now) {
          if (started === null) started = now;
          var progress = Math.min(1, (now - started) / duration);
          showEpoch(Math.round(progress * run.epochs));
          if (progress < 1) requestAnimationFrame(tick);
          else { replay.textContent = "Train it again"; replay.parentNode.hidden = false; }
        };
        requestAnimationFrame(tick);
      };
      showEpoch(0);
      replay.addEventListener("click", train);
      if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
        replay.textContent = "Train it";
        replay.parentNode.hidden = false;
      } else {
        setTimeout(train, 800);
      }
    }
  });
})();
