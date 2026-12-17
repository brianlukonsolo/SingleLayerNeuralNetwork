package com.brianlukonsolo.singlelayer_neural_network.app;

import com.brianlukonsolo.singlelayer_neural_network.app.Terminal.Style;
import com.brianlukonsolo.singlelayer_neural_network.app.TextTable.Align;
import com.brianlukonsolo.singlelayer_neural_network.model.NeuralNetwork;
import com.brianlukonsolo.singlelayer_neural_network.training.TrainingListener;
import com.brianlukonsolo.singlelayer_neural_network.training.TrainingSettings;

import java.io.PrintStream;

/**
 * Prints training progress as it happens.
 *
 * <ul>
 *   <li><b>Table</b> (default): one row per epoch with the outputs, the total error, the
 *       largest distance from a target, and a progress bar.</li>
 *   <li><b>Full</b>: a short block per epoch that also shows the hidden-layer outputs and
 *       every weight.</li>
 * </ul>
 */
final class TrainingLog implements TrainingListener {

    private static final int DECIMALS = 6;
    private static final int BAR_WIDTH = 14;

    private final PrintStream out;
    private final Terminal terminal;
    private final double[] targets;
    private final double tolerance;
    private final boolean full;
    private final TextTable table;
    private double startingDeviation;

    TrainingLog(PrintStream out, Terminal terminal, double[] targets, TrainingSettings settings, boolean full) {
        this.out = out;
        this.terminal = terminal;
        this.targets = targets.clone();
        this.tolerance = settings.getAcceptableDeviation();
        this.full = full;
        this.table = createTable(targets.length, settings.getEpochLimit());
    }

    @Override
    public void onEpoch(int epoch, NeuralNetwork network, double[] outputs, double totalError) {
        double deviation = maxDeviation(outputs);
        if (epoch == 0) {
            startingDeviation = deviation;
            if (!full) {
                print(table.top());
                print(table.header());
                print(table.divider());
            }
        }
        if (full) {
            printBlock(epoch, network, outputs, totalError, deviation);
        } else {
            printRow(epoch, outputs, totalError, deviation);
        }
    }

    /** Closes the table once training has stopped. */
    void finish() {
        if (!full) {
            print(table.bottom());
        }
    }

    // ---------------------------------------------------------------- table mode

    private TextTable createTable(int outputCount, int epochLimit) {
        int columns = outputCount + 4;
        String[] headers = new String[columns];
        Align[] alignment = new Align[columns];
        int[] widths = new int[columns];

        headers[0] = "Epoch";
        widths[0] = String.valueOf(Math.max(epochLimit, 0)).length();
        for (int o = 0; o < outputCount; o++) {
            headers[1 + o] = "o" + (o + 1);
            widths[1 + o] = DECIMALS + 2;
        }
        headers[columns - 3] = "Total error";
        headers[columns - 2] = "Max |o-t|";
        widths[columns - 2] = DECIMALS + 2;
        headers[columns - 1] = "Progress";
        widths[columns - 1] = BAR_WIDTH;

        for (int column = 0; column < columns; column++) {
            alignment[column] = Align.RIGHT;
        }
        alignment[columns - 1] = Align.LEFT;
        return new TextTable(terminal, headers, alignment, widths);
    }

    private void printRow(int epoch, double[] outputs, double totalError, double deviation) {
        String[] cells = new String[outputs.length + 4];
        cells[0] = String.valueOf(epoch);
        for (int o = 0; o < outputs.length; o++) {
            cells[1 + o] = Numbers.fixed(outputs[o], DECIMALS);
        }
        cells[cells.length - 3] = Numbers.scientific(totalError);
        cells[cells.length - 2] = deviationText(deviation);
        cells[cells.length - 1] = progressBar(deviation);
        print(table.row(cells));
    }

    // ---------------------------------------------------------------- full mode

    private void printBlock(int epoch, NeuralNetwork network, double[] outputs, double totalError, double deviation) {
        String title = epoch == 0 ? "Epoch 0 (start)" : "Epoch " + epoch;
        String rule = terminal.style(Terminal.repeat(terminal.border(Terminal.Border.HORIZONTAL), 4), Style.DIM);
        if (epoch > 0) {
            out.println();
        }
        print(rule + " " + terminal.style(title, Style.BOLD) + "   "
                + label("total error ") + Numbers.scientific(totalError) + "   "
                + label("max |o-t| ") + deviationText(deviation) + "   " + progressBar(deviation));
        print("  " + label("outputs   o = ") + Numbers.vector(outputs, DECIMALS));
        print("  " + label("hidden    h = ") + Numbers.vector(network.getHiddenLayer().getOutputs(), DECIMALS));
        print("  " + label("weights   w = ") + Numbers.vector(network.getHiddenLayer().getAllWeights(), DECIMALS)
                + label("  input " + terminal.arrow() + " hidden"));
        print("  " + label("              ") + Numbers.vector(network.getOutputLayer().getAllWeights(), DECIMALS)
                + label("  hidden " + terminal.arrow() + " output"));
    }

    // ---------------------------------------------------------------- shared helpers

    private double maxDeviation(double[] outputs) {
        double largest = 0.0;
        for (int o = 0; o < outputs.length; o++) {
            largest = Math.max(largest, Math.abs(outputs[o] - targets[o]));
        }
        return largest;
    }

    private String deviationText(double deviation) {
        String text = Numbers.fixed(deviation, DECIMALS);
        return deviation < tolerance ? terminal.style(text, Style.GREEN, Style.BOLD) : text;
    }

    /**
     * How far the largest deviation has come from its starting value towards the tolerance.
     * The scale is logarithmic, so the slow final approach still shows visible movement.
     */
    private String progressBar(double deviation) {
        double fraction;
        if (deviation < tolerance) {
            fraction = 1.0;
        } else {
            fraction = Math.log(startingDeviation / deviation) / Math.log(startingDeviation / tolerance);
            if (Double.isNaN(fraction) || fraction < 0) {
                fraction = 0.0;
            }
        }
        int filled = (int) Math.round(fraction * BAR_WIDTH);
        if (fraction < 1.0) {
            filled = Math.min(filled, BAR_WIDTH - 1); // a full bar means "within tolerance"
        }
        Style color = fraction >= 1.0 ? Style.GREEN : Style.CYAN;
        return terminal.style(Terminal.repeat(terminal.barFilled(), filled), color)
                + terminal.style(Terminal.repeat(terminal.barEmpty(), BAR_WIDTH - filled), Style.DIM);
    }

    private String label(String text) {
        return terminal.style(text, Style.DIM);
    }

    private void print(String line) {
        out.println(ConsoleReporter.INDENT + line);
    }
}
