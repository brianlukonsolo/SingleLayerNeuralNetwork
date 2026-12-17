package com.brianlukonsolo.singlelayer_neural_network.app;

import com.brianlukonsolo.singlelayer_neural_network.app.Terminal.Border;
import com.brianlukonsolo.singlelayer_neural_network.app.Terminal.Style;
import com.brianlukonsolo.singlelayer_neural_network.app.TextTable.Align;
import com.brianlukonsolo.singlelayer_neural_network.model.Layer;
import com.brianlukonsolo.singlelayer_neural_network.model.NeuralNetwork;
import com.brianlukonsolo.singlelayer_neural_network.training.TrainingResult;
import com.brianlukonsolo.singlelayer_neural_network.training.TrainingSettings;

import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Prints the program's report: the title, section headings, the run's setup, the result and
 * the learned weights. (Live progress during training is printed by {@link TrainingLog}.)
 *
 * <p>Keeping all printing in the {@code app} package leaves the network and training code
 * free of console output.
 */
final class ConsoleReporter {

    /** Every line is indented by this much, for a calm left margin. */
    static final String INDENT = "  ";

    /** The width of the title box and section rules. */
    private static final int WIDTH = 76;
    private static final int KEY_WIDTH = 24;
    private static final int DECIMALS = 6;

    private final PrintStream out;
    private final Terminal terminal;

    ConsoleReporter(PrintStream out, Terminal terminal) {
        this.out = out;
        this.terminal = terminal;
    }

    void printTitle(String version, String author) {
        String horizontal = Terminal.repeat(terminal.border(Border.HORIZONTAL), WIDTH - 2);
        out.println();
        print(dim(terminal.border(Border.TOP_LEFT) + horizontal + terminal.border(Border.TOP_RIGHT)));
        printBoxLine(terminal.style("SINGLE LAYER NEURAL NETWORK", Style.BOLD), dim("v" + version));
        printBoxLine("Backpropagation from scratch, in pure Java", "");
        printBoxLine(dim("by " + author), "");
        print(dim(terminal.border(Border.BOTTOM_LEFT) + horizontal + terminal.border(Border.BOTTOM_RIGHT)));
    }

    /** A bold heading followed by a faint rule that runs to the right margin. */
    void printSection(String title) {
        String heading = title.toUpperCase(Locale.ROOT);
        String rule = Terminal.repeat(terminal.border(Border.HORIZONTAL), WIDTH - heading.length() - 1);
        out.println();
        print(terminal.style(heading, Style.BOLD, Style.CYAN) + " " + dim(rule));
        out.println();
    }

    void printHint(String text) {
        print(dim(text));
    }

    void printWarning(String text) {
        print(terminal.style("! " + text, Style.YELLOW));
    }

    void printError(String text) {
        print(terminal.style("! " + text, Style.RED, Style.BOLD));
    }

    void printNetwork(NeuralNetwork network) {
        Layer hidden = network.getHiddenLayer();
        Layer output = network.getOutputLayer();
        int weights = hidden.size() * hidden.getInputCount() + output.size() * output.getInputCount();
        String arrow = " " + terminal.arrow() + " ";

        printEntry("Architecture", network.getInputCount() + " inputs" + arrow + hidden.size() + " hidden"
                + arrow + output.size() + " outputs  " + dim("(fully connected)"));
        printEntry("Activation", "logistic sigmoid  " + dim("1 / (1 + e^-z)"));
        printEntry("Trainable weights", String.valueOf(weights));
        printEntry("Biases (fixed)", "hidden " + Numbers.plain(hidden.getBias())
                + dim(" " + terminal.separator() + " ") + "output " + Numbers.plain(output.getBias()));
    }

    void printSetup(double[] inputs, double[] targets, TrainingSettings settings, boolean fullLog) {
        printEntry("Inputs", "x = " + Numbers.plainVector(inputs));
        printEntry("Targets", "t = " + Numbers.plainVector(targets));
        printEntry("Learning rate", Numbers.plain(settings.getLearningRate()));
        printEntry("Acceptable deviation", terminal.plusMinus() + Numbers.plain(settings.getAcceptableDeviation()));
        printEntry("Epoch limit", String.valueOf(settings.getEpochLimit()));
        printEntry("Log detail", fullLog ? "full (outputs, hidden layer and weights)" : "table");
        out.println();
    }

    void printResult(TrainingResult result, double[] targets, TrainingSettings settings, long elapsedMillis) {
        String epochs = result.getEpochs() + (result.getEpochs() == 1 ? " epoch" : " epochs");
        String time = dim("  " + terminal.separator() + "  " + elapsedMillis + " ms");
        if (result.isSuccessful()) {
            print(terminal.style(terminal.bullet() + " Trained successfully in " + epochs, Style.GREEN, Style.BOLD) + time);
        } else {
            print(terminal.style(terminal.bullet() + " Epoch limit reached after " + epochs
                    + ": not every target was met", Style.RED, Style.BOLD) + time);
        }
        out.println();

        double[] outputs = result.getFinalOutputs();
        List<String[]> rows = new ArrayList<>();
        for (int o = 0; o < outputs.length; o++) {
            double deviation = outputs[o] - targets[o];
            boolean within = Math.abs(deviation) < settings.getAcceptableDeviation();
            rows.add(new String[]{
                    "o" + (o + 1),
                    Numbers.fixed(targets[o], DECIMALS),
                    Numbers.fixed(outputs[o], DECIMALS),
                    Numbers.signed(deviation, DECIMALS),
                    within ? terminal.style("within", Style.GREEN) : terminal.style("outside", Style.RED)});
        }
        TextTable table = TextTable.fitting(terminal,
                new String[]{"Output", "Target", "Actual", "Deviation", "Status"},
                new Align[]{Align.LEFT, Align.RIGHT, Align.RIGHT, Align.RIGHT, Align.LEFT}, rows);
        printAll(table.render(rows));

        out.println();
        printEntry("Total error", "E = " + Numbers.scientific(result.getFinalError()));
        printEntry("Tolerance", terminal.plusMinus() + Numbers.plain(settings.getAcceptableDeviation())
                + dim("  (every output must be this close to its target)"));
    }

    void printWeights(NeuralNetwork network, double[] startingHiddenWeights, double[] startingOutputWeights) {
        List<String[]> rows = new ArrayList<>();
        addWeightRows(rows, "x", "h", network.getHiddenLayer(), startingHiddenWeights, 1);
        addWeightRows(rows, "h", "o", network.getOutputLayer(), startingOutputWeights, rows.size() + 1);

        TextTable table = TextTable.fitting(terminal,
                new String[]{"Weight", "Connection", "Start", "Final", "Change"},
                new Align[]{Align.LEFT, Align.LEFT, Align.RIGHT, Align.RIGHT, Align.RIGHT}, rows);
        printAll(table.render(rows));
    }

    /** One row per weight, numbered w1, w2, ... in the order the layer stores them. */
    private void addWeightRows(List<String[]> rows, String from, String to, Layer layer,
                               double[] startingWeights, int firstNumber) {
        double[] finalWeights = layer.getAllWeights();
        int inputs = layer.getInputCount();
        for (int w = 0; w < finalWeights.length; w++) {
            String connection = from + (w % inputs + 1) + " " + terminal.arrow() + " " + to + (w / inputs + 1);
            rows.add(new String[]{
                    "w" + (firstNumber + w),
                    connection,
                    Numbers.fixed(startingWeights[w], DECIMALS),
                    Numbers.fixed(finalWeights[w], DECIMALS),
                    Numbers.signed(finalWeights[w] - startingWeights[w], DECIMALS)});
        }
    }

    // ---------------------------------------------------------------- helpers

    private void printBoxLine(String left, String right) {
        int space = WIDTH - 6 - Terminal.visibleLength(left) - Terminal.visibleLength(right);
        String edge = dim(terminal.border(Border.VERTICAL));
        print(edge + "  " + left + Terminal.repeat(" ", space) + right + "  " + edge);
    }

    private void printEntry(String key, String value) {
        print(dim(Terminal.padRight(key, KEY_WIDTH)) + value);
    }

    private void printAll(List<String> lines) {
        for (String line : lines) {
            print(line);
        }
    }

    private String dim(String text) {
        return terminal.style(text, Style.DIM);
    }

    private void print(String line) {
        out.println(INDENT + line);
    }
}
