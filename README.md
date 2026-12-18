<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" alt="Single Layer Neural Network: a 2-2-2 sigmoid network trained by backpropagation, written from first principles in pure Java" width="100%">
  </picture>
</p>

<p align="center">🌐 <strong><a href="https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/">Open the live project page →</a></strong></p>

<p align="center">
  <b>A tiny, readable neural network written from scratch in pure Java. No libraries, no magic.</b><br>
  Pick the inputs, pick the outputs you want, and watch it learn one epoch at a time. 🧠⚡
</p>

<p align="center">
  <img alt="Java 8+" src="https://img.shields.io/badge/Java-8%2B-ED8B00?logo=openjdk&logoColor=white">
  <img alt="Dependencies: none" src="https://img.shields.io/badge/dependencies-none-2ea44f">
  <img alt="IntelliJ IDEA ready" src="https://img.shields.io/badge/IntelliJ_IDEA-ready-000000?logo=intellijidea&logoColor=white">
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> •
  <a href="#-using-the-program">Usage</a> •
  <a href="#-example-run">Example</a> •
  <a href="#-how-it-learns">How it learns</a> •
  <a href="#-the-book">Book</a> •
  <a href="https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/playground.html">Live demo</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-customising">Customising</a>
</p>

---

<!-- project-demo:start -->
## 🎬 30-second recorded demo


<!-- source-stats:start -->
📏 **2,876 source lines of code** · **Languages:** Java, Python, JavaScript, CSS, HTML.

<details>
<summary>Exact source lines by language</summary>

| Language | Source lines |
| --- | ---: |
| Java | 1,108 |
| Python | 668 |
| JavaScript | 655 |
| CSS | 372 |
| HTML | 73 |
| **Total** | **2,876** |

</details>

<sub>First-party source + tests; scc 4.1.0; excludes blank/comment, vendor, generated, docs and data Counted 18 Dec 2026.</sub>
<!-- source-stats:end -->

<p align="center"><img src="docs/site/demo.gif" width="840" alt="Neural Networks from Scratch — 30-second recorded demonstration"></p>

30-second browser playback of real 2-2-2 network calculations using the book’s worked-example and slower-rate presets. The browser computes each training run; the controls replay its epochs.
<!-- project-demo:end -->

## 🧠 What is this?

A personal Java project for experimenting with artificial neural networks. The network has an **input layer**, one **hidden layer** and an **output layer**, and it learns using **backpropagation** and **gradient descent**.

You give it two input numbers and the two output numbers you'd like it to produce. It then adjusts its weights, epoch after epoch, until its outputs land close enough to your targets, and it reports every step so you can see the learning happen.

📘 Want to understand every number it prints? Read the e-book **[Neural Networks from Scratch](#-the-book)**, a hands-on course in plain algebra: no Greek letters, just school algebra and a calculator.

🌐 Or try it first, with nothing to install: **[read the book online](https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/)** or **[train the network in your browser](https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/playground.html)**.

## ✨ Features

- 🧮 **Built from scratch.** Every neuron, weight and derivative is plain Java you can read.
- 🎛️ **Interactive setup.** Enter the inputs and targets, or just press Enter to accept the suggested values of the worked example.
- 📈 **Watch it learn.** A live table prints one row per epoch: the outputs, the total error, the largest distance from a target and a progress bar.
- 🔍 **Full detail on demand.** Switch the log to *full* to also see the hidden-layer outputs and all eight weights every epoch.
- 🧾 **Clear results.** A summary table compares every output with its target, and a second table shows how each weight changed.
- 🎨 **Looks good anywhere.** Colours and box-drawing characters are used where the console supports them, with plain ASCII as a fallback.
- 🛡️ **Typo-friendly.** Type something that isn't a number and you're simply asked again.
- 📦 **Zero dependencies.** All you need is a JDK.

## 🗺️ The network at a glance

<p align="center">
  <img src="assets/network-architecture.svg" alt="Diagram of the 2-2-2 network: inputs x1 and x2 feed hidden neurons h1 and h2 through weights w1 to w4; the hidden neurons feed outputs o1 and o2 through weights w5 to w8; fixed biases b1 = 0.35 and b2 = 0.60 feed the hidden and output layers" width="92%">
</p>
<p align="center"><sub><b>Figure 1.</b> The 2–2–2 network with its starting weights. Solid arrows are the eight trainable weights; dashed arrows are the fixed biases. The input and target values shown are those of the worked example.</sub></p>

Every solid arrow is a **weight**, and the network learns by adjusting those eight weights. Each layer also adds a fixed **bias**. The starting values are:

| Weight | Connects | Starting value |
|---|---|---|
| w1, w2 | x1, x2 → h1 | `0.15`, `0.20` |
| w3, w4 | x1, x2 → h2 | `0.25`, `0.30` |
| w5, w6 | h1, h2 → o1 | `0.40`, `0.45` |
| w7, w8 | h1, h2 → o2 | `0.50`, `0.55` |
| b1 / b2 | hidden layer / output layer | `0.35` / `0.60` |

## 🚀 Quick start

### ✅ Prerequisites

- ☕ **JDK 8 or newer.** Run `java -version` to check.

### ▶️ Option 1: IntelliJ IDEA

1. Open the project folder in IntelliJ IDEA.
2. Open `src/.../app/NeuralNetworkApp.java`.
3. Click the green ▶️ next to `main` (or use the ready-made **NeuralNetworkApp** run configuration).

### 📦 Option 2: Run the ready-made JAR

```bash
java -jar out/artifacts/SingleLayerNeuralNetwork_jar/SingleLayerNeuralNetwork.jar
```

### 🛠️ Option 3: Compile it yourself

**macOS / Linux / Git Bash**

```bash
javac -d build $(find src -name "*.java")
java -cp build com.brianlukonsolo.singlelayer_neural_network.app.NeuralNetworkApp
```

**Windows PowerShell**

```powershell
javac -d build (Get-ChildItem -Recurse src -Filter *.java).FullName
java -cp build com.brianlukonsolo.singlelayer_neural_network.app.NeuralNetworkApp
```

### 🎨 Command-line options

| Option | What it does |
|---|---|
| `--color` | Always use colours. |
| `--no-color` | Never use colours. Setting the `NO_COLOR` environment variable does the same. |
| `--ascii` | Draw tables with plain ASCII characters (`+ - \|`) only. |
| `--help` | Show the options and exit. |

Without options, the program works it out by itself: colours are switched on in IntelliJ IDEA and in terminals that support them, and box-drawing characters are used whenever the console's character set has them.

## 🎮 Using the program

The program asks a few questions, one at a time. Any number works, whole or decimal. Each question shows a suggested answer in `[brackets]`; **press Enter to accept it**. Pressing Enter at every question runs the worked example.

| # | You're asked for | What it means | Suggested |
|---|---|---|---|
| 1 | **Input x1** | The first value fed into the network | `0.05` |
| 2 | **Input x2** | The second value fed into the network | `0.1` |
| 3 | **Target for o1** | The value output 1 should learn to produce | `0.01` |
| 4 | **Target for o2** | The value output 2 should learn to produce | `0.99` |
| 5 | **Change training settings?** | `y` to fine-tune training, `n` (or Enter) to keep the defaults | `n` |

> [!TIP]
> ⌨️ You can also type several answers on one line, separated by spaces, such as `0.05 0.1 0.01 0.99`.

### ⚙️ Training settings

Answer `y` at step 5 to fine-tune training:

| Setting | Default | What it does |
|---|---|---|
| **Learning rate** | `40.5` | How big a step each weight takes per epoch. Bigger usually means faster, but it can overshoot. |
| **Acceptable deviation** | `0.01` | Training succeeds when **every** output is within ± this amount of its **target**. |
| **Epoch limit** | `10000` | A safety net: the maximum number of epochs before the network gives up. |
| **Log detail** | `1` | `1` = one table row per epoch; `2` = full detail, including the hidden-layer outputs and every weight. |

Finally, press **Enter** ⏎ and watch it train! 🏋️

> [!TIP]
> 🎯 **Keep your targets between 0 and 1.** Every neuron uses the sigmoid function, so outputs always stay strictly between 0 and 1. If you choose a target outside that range, the program warns you, and the network gets as close as it can before hitting the epoch limit.

## 📺 Example run

The worked example, with the suggested answers and the default settings:

<p align="center">
  <img src="assets/terminal-demo.png" alt="Screenshot of a full run in a terminal: the title box, the network summary, the configuration questions, a training table with a progress bar per epoch, the result table and the learned weights" width="720">
</p>
<p align="center"><sub><b>Figure 2.</b> A complete run in a terminal. Rows for epochs 6 to 61 are left out of the screenshot to keep it short; the program prints every epoch.</sub></p>

<details>
<summary>📄 <b>Show the same run as text</b></summary>

```text
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  SINGLE LAYER NEURAL NETWORK                                       v2.0  │
  │  Backpropagation from scratch, in pure Java                              │
  │  by Brian Lukonsolo                                                      │
  └──────────────────────────────────────────────────────────────────────────┘

  NETWORK ────────────────────────────────────────────────────────────────────

  Architecture            2 inputs → 2 hidden → 2 outputs  (fully connected)
  Activation              logistic sigmoid  1 / (1 + e^-z)
  Trainable weights       8
  Biases (fixed)          hidden 0.35 · output 0.6

  CONFIGURATION ──────────────────────────────────────────────────────────────

  Press Enter to accept the suggested value in [brackets].
  Targets must lie strictly between 0 and 1.

  » Input x1                            [0.05]    0.05
  » Input x2                            [0.1]     0.10
  » Target for o1                       [0.01]    0.01
  » Target for o2                       [0.99]    0.99
  » Change training settings?           [y/N]

  SETUP ──────────────────────────────────────────────────────────────────────

  Inputs                  x = [0.05, 0.1]
  Targets                 t = [0.01, 0.99]
  Learning rate           40.5
  Acceptable deviation    ±0.01
  Epoch limit             10000
  Log detail              table

  Press Enter to start training...

  TRAINING ───────────────────────────────────────────────────────────────────

  ┌───────┬──────────┬──────────┬─────────────┬───────────┬────────────────┐
  │ Epoch │       o1 │       o2 │ Total error │ Max |o-t| │ Progress       │
  ├───────┼──────────┼──────────┼─────────────┼───────────┼────────────────┤
  │     0 │ 0.751365 │ 0.772928 │  2.9837e-01 │  0.741365 │ ░░░░░░░░░░░░░░ │
  │     1 │ 0.054162 │ 0.910064 │  4.1700e-03 │  0.079936 │ ███████░░░░░░░ │
  │     2 │ 0.050809 │ 0.924343 │  2.9881e-03 │  0.065657 │ ████████░░░░░░ │
  │     3 │ 0.048053 │ 0.933118 │  2.3418e-03 │  0.056882 │ ████████░░░░░░ │
  │     4 │ 0.045733 │ 0.939262 │  1.9256e-03 │  0.050738 │ █████████░░░░░ │
  │     5 │ 0.043744 │ 0.943888 │  1.6325e-03 │  0.046112 │ █████████░░░░░ │
  │     : │        : │        : │           : │         : │ 56 not shown   │
  │    62 │ 0.019814 │ 0.979523 │  1.0303e-04 │  0.010477 │ █████████████░ │
  │    63 │ 0.019700 │ 0.979650 │  1.0061e-04 │  0.010350 │ █████████████░ │
  │    64 │ 0.019590 │ 0.979774 │  9.8267e-05 │  0.010226 │ █████████████░ │
  │    65 │ 0.019481 │ 0.979895 │  9.6005e-05 │  0.010105 │ █████████████░ │
  │    66 │ 0.019375 │ 0.980013 │  9.3820e-05 │  0.009987 │ ██████████████ │
  └───────┴──────────┴──────────┴─────────────┴───────────┴────────────────┘

  RESULT ─────────────────────────────────────────────────────────────────────

  ■ Trained successfully in 66 epochs  ·  24 ms

  ┌────────┬──────────┬──────────┬───────────┬────────┐
  │ Output │   Target │   Actual │ Deviation │ Status │
  ├────────┼──────────┼──────────┼───────────┼────────┤
  │ o1     │ 0.010000 │ 0.019375 │ +0.009375 │ within │
  │ o2     │ 0.990000 │ 0.980013 │ -0.009987 │ within │
  └────────┴──────────┴──────────┴───────────┴────────┘

  Total error             E = 9.3820e-05
  Tolerance               ±0.01  (every output must be this close to its target)

  LEARNED WEIGHTS ────────────────────────────────────────────────────────────

  ┌────────┬────────────┬──────────┬───────────┬───────────┐
  │ Weight │ Connection │    Start │     Final │    Change │
  ├────────┼────────────┼──────────┼───────────┼───────────┤
  │ w1     │ x1 → h1    │ 0.150000 │  0.243027 │ +0.093027 │
  │ w2     │ x2 → h1    │ 0.200000 │  0.386054 │ +0.186054 │
  │ w3     │ x1 → h2    │ 0.250000 │  0.341398 │ +0.091398 │
  │ w4     │ x2 → h2    │ 0.300000 │  0.482796 │ +0.182796 │
  │ w5     │ h1 → o1    │ 0.400000 │ -3.778665 │ -4.178665 │
  │ w6     │ h2 → o1    │ 0.450000 │ -3.753930 │ -4.203930 │
  │ w7     │ h1 → o2    │ 0.500000 │  2.709230 │ +2.209230 │
  │ w8     │ h2 → o2    │ 0.550000 │  2.772397 │ +2.222397 │
  └────────┴────────────┴──────────┴───────────┴───────────┘
```

</details>

🎉 Both outputs are now within `0.01` of their targets (`0.01` and `0.99`).

## 🔬 How it learns

Every **epoch** runs one round of the classic backpropagation recipe. The formulas are written in plain algebra, just like in [the book](#-the-book): `×` means multiply, and the number in a name such as `w5` or `h1` is part of the name, not a power.

**1. ➡️ Forward pass.** Each neuron multiplies its inputs by their weights, adds them up together with its layer's bias (that sum is the neuron's *total*), and squashes the total with the sigmoid function:

```text
sigmoid(z) = 1 / (1 + e^(-z))

h1 = sigmoid(w1 × x1 + w2 × x2 + b1)        o1 = sigmoid(w5 × h1 + w6 × h2 + b2)
h2 = sigmoid(w3 × x1 + w4 × x2 + b1)        o2 = sigmoid(w7 × h1 + w8 × h2 + b2)
```

**2. 📏 Measure the error.** Take each output's distance from its target, square it, halve it, and add up the results:

```text
E = 0.5 × (t1 - o1)² + 0.5 × (t2 - o2)²
```

**3. ⬅️ Share out the blame.** Work out how much each neuron is to blame for the error (textbooks and the code call this its *delta*). An output neuron compares itself with its target. A hidden neuron collects blame from the outputs it feeds, using the output weights as they were *before* this epoch's update:

```text
blame_o1 = (o1 - t1) × o1 × (1 - o1)
blame_o2 = (o2 - t2) × o2 × (1 - o2)

blame_h1 = (blame_o1 × w5 + blame_o2 × w7) × h1 × (1 - h1)
blame_h2 = (blame_o1 × w6 + blame_o2 × w8) × h2 × (1 - h2)
```

**4. 🔧 Update the weights.** Every weight takes a step downhill, sized by the learning rate:

```text
new weight = weight - rate × (blame of the neuron it feeds) × (value coming in along it)

for example:   new w5 = w5 - rate × blame_o1 × h1
               new w1 = w1 - rate × blame_h1 × x1
```

**5. 🔁 Repeat** until every output is within the acceptable deviation (`0.01`) of its target, or the epoch limit is reached.

> [!NOTE]
> 🔒 As in the worked example this project is based on, the biases stay fixed. Only the eight weights learn.

<p align="center">
  <img src="assets/training-error.svg" alt="Log-log plot of the largest distance between an output and its target against the epoch, for learning rates 40.5 and 0.5. Both fall below the 0.01 tolerance line: the first at epoch 66, the second at epoch 5,500." width="88%">
</p>
<p align="center"><sub><b>Figure 3.</b> How quickly the outputs approach their targets on the worked example. With the default learning rate of 40.5 the network is close enough after 66 epochs; with the tutorial's rate of 0.5 it takes 5,500. Data produced by this program.</sub></p>

## 📘 The book

New to neural networks, or put off by the symbols? **[Neural Networks from Scratch: A Hands-On Course in Plain Algebra](docs/neural-network-course.pdf)** is a 51-page e-book (PDF) that teaches exactly how this program learns, using nothing more than school algebra and a calculator.

<p align="center">
  <a href="docs/neural-network-course.pdf"><img src="docs/course/preview.png" alt="Three pages of the book: the cover, the opening page of Chapter 4 on the forward pass with worked calculations, and the one-page formula sheet" width="100%"></a>
</p>

- ✍️ **No scary symbols.** No σ, Σ, δ, η or ∂. Every formula is written in plain algebra, with words such as *sigmoid*, *blame*, *slope* and *rate*. A translator at the back maps the textbook symbols to plain words.
- 🧮 **Every number by hand.** You work out the first epoch yourself, step by step, and check each result against the program's output.
- 🧭 **Twelve short chapters in four parts**, from "what is a neuron?" through the forward pass, the error, slopes, blame and weight updates, to the training loop and the matching Java code.
- 🎯 **Exercises with worked answers**, five projects to try, a glossary, a one-page formula sheet and an index.
- 📖 **Laid out like a printed book**: a 7 × 10 inch page, running heads, and clickable contents, cross-references, index and bookmarks.
- 🌐 **[A web edition](https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/) with a [live network](https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/playground.html).** The same book as web pages, for phones and desktops, with a dark mode. Its **live network** page runs this program in the browser: change the inputs, targets or learning rate, then play the training back one epoch at a time, with every calculation worked out as in the book.

> [!TIP]
> 🛠️ The book is built from [`docs/course/course.src.html`](docs/course/course.src.html). To rebuild the PDF after editing it, run `python docs/course/build.py` (needs Microsoft Edge, plus `pip install pymupdf pyphen`); it also redraws the cover and the preview above. `python docs/course/make_figures.py` redraws the figures.
>
> 🌐 `python docs/course/build_web.py` rebuilds the web edition from the same source (plain Python, nothing to install). To read it on your own machine, run `python -m http.server --directory docs` and open <http://localhost:8000>. GitHub Pages serves it from the `docs` folder on `master`, so pushing a rebuilt site updates it online.

## 📁 Project structure

```text
SingleLayerNeuralNetwork/
├── 📘 docs/
│   ├── neural-network-course.pdf   The e-book
│   ├── index.html                  Home page of the web edition
│   ├── playground.html             The live network
│   ├── book/                       One web page per chapter
│   ├── web/                        The site's styles, scripts and images
│   └── course/                     The book's source, figures and build scripts
├── 🖼️ assets/
│   ├── banner-light.svg / banner-dark.svg   The header of this README
│   ├── logo.svg                    Square project logo
│   ├── network-architecture.svg    Figure 1
│   ├── terminal-demo.png           Figure 2
│   └── training-error.svg          Figure 3
├── 📦 out/artifacts/SingleLayerNeuralNetwork_jar/
│   └── SingleLayerNeuralNetwork.jar    Ready-to-run JAR
└── 📂 src/com/brianlukonsolo/singlelayer_neural_network/
    ├── 🎮 app/
    │   ├── NeuralNetworkApp.java   main(): asks the questions, trains, prints the results
    │   ├── ConsoleInput.java       Questions with suggested answers; asks again after a typo
    │   ├── ConsoleReporter.java    The title, section headings, setup, result and weights
    │   ├── TrainingLog.java        The live per-epoch table (or full detail)
    │   ├── TextTable.java          Draws bordered tables
    │   ├── Terminal.java           Detects colour and character support; styles text
    │   └── Numbers.java            Reading and formatting numbers
    ├── 🧠 model/
    │   ├── NeuralNetwork.java      Forward pass and backpropagation
    │   ├── Layer.java              A column of neurons
    │   ├── Neuron.java             Weights, bias, output and delta
    │   └── Sigmoid.java            The activation function and its derivative
    └── 🏋️ training/
        ├── Trainer.java            The epoch loop and stopping rules
        ├── TrainingSettings.java   Learning rate, deviation and epoch limit (with defaults)
        ├── TrainingResult.java     How a training run ended
        └── TrainingListener.java   A hook for watching progress, epoch by epoch
```

The three packages each have one job: 🧠 `model` does the maths, 🏋️ `training` runs the loop, and 🎮 `app` talks to you. None of the maths prints anything, so it's easy to reuse or test on its own.

## 🧩 Customising

| I want to… | Do this |
|---|---|
| Change the starting weights or biases | Edit the constants at the top of `NeuralNetworkApp.java` |
| Add an input | Add a weight (a column) to every row of `HIDDEN_LAYER_WEIGHTS` |
| Add a hidden neuron | Add a row to `HIDDEN_LAYER_WEIGHTS` and a column to every row of `OUTPUT_LAYER_WEIGHTS` |
| Add an output | Add a row to `OUTPUT_LAYER_WEIGHTS` |
| Change the default learning rate, deviation or epoch limit | Edit the `DEFAULT_…` constants in `TrainingSettings.java` |
| *(after resizing)* | Nothing else! The app asks for as many inputs and targets as the network has, the tables grow to match, and a size mismatch is reported with a clear message. |
| Change the suggested answers | Edit `SUGGESTED_INPUTS` and `SUGGESTED_TARGETS` in `NeuralNetworkApp.java` |
| Train without printing every epoch | Pass `TrainingListener.SILENT` to the `Trainer` |
| Change what each epoch prints | Edit `TrainingLog.java` |
| Change the colours or table characters | Edit `Terminal.java` |

## ⚠️ Good to know

- 🎯 **Targets must be strictly between 0 and 1**, because of the sigmoid.
- 1️⃣ **It learns one example.** This is a hands-on demo of backpropagation (one set of inputs mapped to one set of outputs), not a general-purpose machine-learning library.
- 🏎️ **The default learning rate is big on purpose.** In the example above, `40.5` reaches the targets in 66 epochs, while `0.5` takes 5,500 (Figure 3). On other problems a large rate can overshoot, so experiment!
- 🖨️ **Every epoch gets a row.** Slow runs produce long tables; *full* log detail prints six lines per epoch.

## 🙌 Credits

The starting weights, biases and example values follow Matt Mazur's excellent [A Step by Step Backpropagation Example](https://mattmazur.com/2015/03/17/a-step-by-step-backpropagation-example/). Read it alongside this code to check every number by hand. ✍️

## 👤 Author

**Brian Lukonsolo** · [@brianlukonsolo](https://github.com/brianlukonsolo)

Thank you for trying my program! 😊

## GitHub Pages

The public project page uses the same repository-name URL convention as Brian’s other projects: [https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/](https://brianlukonsolo.github.io/SingleLayerNeuralNetwork/). Pages publishes from `main` → `/docs`, so commits pushed to `main` update the site automatically.

The existing book, playground, styling, and assets are preserved. Only repository discovery and publishing documentation were added.
