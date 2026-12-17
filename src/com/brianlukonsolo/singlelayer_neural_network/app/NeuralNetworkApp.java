package com.brianlukonsolo.singlelayer_neural_network.app;

import com.brianlukonsolo.singlelayer_neural_network.model.Layer;
import com.brianlukonsolo.singlelayer_neural_network.model.NeuralNetwork;
import com.brianlukonsolo.singlelayer_neural_network.training.Trainer;
import com.brianlukonsolo.singlelayer_neural_network.training.TrainingResult;
import com.brianlukonsolo.singlelayer_neural_network.training.TrainingSettings;

import java.io.PrintStream;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * The program's entry point: asks the user how to set up the network, trains it, and
 * prints the results.
 *
 * <p>Command-line options: {@code --color}, {@code --no-color}, {@code --ascii}, {@code --help}.
 */
public final class NeuralNetworkApp {

    static final String VERSION = "2.0";
    static final String AUTHOR = "Brian Lukonsolo";

    // Starting values for the network. They match the classic step-by-step backpropagation
    // example (see the README), so every run is reproducible and can be checked by hand.
    //
    // Each row is one neuron; each column is the weight that neuron gives to one of its inputs.
    //   - To add a network input:  add a column to every row of HIDDEN_LAYER_WEIGHTS.
    //   - To add a hidden neuron:  add a row to HIDDEN_LAYER_WEIGHTS and a column to every row
    //                              of OUTPUT_LAYER_WEIGHTS.
    //   - To add a network output: add a row to OUTPUT_LAYER_WEIGHTS.
    // The app then asks for the right number of inputs and targets automatically.

    private static final double[][] HIDDEN_LAYER_WEIGHTS = {
            {0.15, 0.20},   // hidden neuron 1: w1 (from input 1), w2 (from input 2)
            {0.25, 0.30},   // hidden neuron 2: w3 (from input 1), w4 (from input 2)
    };
    private static final double HIDDEN_LAYER_BIAS = 0.35;

    private static final double[][] OUTPUT_LAYER_WEIGHTS = {
            {0.40, 0.45},   // output neuron 1: w5 (from hidden 1), w6 (from hidden 2)
            {0.50, 0.55},   // output neuron 2: w7 (from hidden 1), w8 (from hidden 2)
    };
    private static final double OUTPUT_LAYER_BIAS = 0.60;

    // Suggested answers, offered in [brackets]: pressing Enter at every question runs the
    // worked example.
    private static final double[] SUGGESTED_INPUTS = {0.05, 0.10};
    private static final double[] SUGGESTED_TARGETS = {0.01, 0.99};

    private static final List<String> OPTIONS = Arrays.asList("--color", "--no-color", "--ascii", "--help", "-h");

    private NeuralNetworkApp() {
        // Not meant to be instantiated.
    }

    public static void main(String[] args) {
        Set<String> flags = new HashSet<>(Arrays.asList(args));
        if (flags.contains("--help") || flags.contains("-h")) {
            printUsage(System.out);
            return;
        }

        Terminal terminal = Terminal.detect(flags.contains("--color"), flags.contains("--no-color"),
                flags.contains("--ascii"));
        ConsoleReporter reporter = new ConsoleReporter(System.out, terminal);
        for (String flag : flags) {
            if (!OPTIONS.contains(flag)) {
                reporter.printWarning("Ignoring unknown option '" + flag + "' (try --help).");
            }
        }

        try {
            run(new ConsoleInput(System.in, System.out, terminal), reporter, terminal);
        } catch (ConsoleInput.InputEndedException e) {
            System.out.println();
            reporter.printError(e.getMessage());
            System.exit(1);
        }
    }

    private static void run(ConsoleInput console, ConsoleReporter reporter, Terminal terminal) {
        NeuralNetwork network = createNetwork();

        reporter.printTitle(VERSION, AUTHOR);
        reporter.printSection("Network");
        reporter.printNetwork(network);

        reporter.printSection("Configuration");
        reporter.printHint("Press Enter to accept the suggested value in [brackets].");
        reporter.printHint("Targets must lie strictly between 0 and 1.");
        System.out.println();
        double[] inputs = readNumbers(console, "Input x", SUGGESTED_INPUTS, network.getInputCount());
        double[] targets = readNumbers(console, "Target for o", SUGGESTED_TARGETS, network.getOutputCount());
        warnAboutUnreachableTargets(targets, reporter);

        TrainingSettings settings = TrainingSettings.defaults();
        boolean fullLog = false;
        if (console.readYesNo("Change training settings?", false)) {
            settings = readTrainingSettings(console);
            fullLog = console.readChoice("Log detail  (1 = table, 2 = full)", 1, 1, 2) == 2;
        }

        reporter.printSection("Setup");
        reporter.printSetup(inputs, targets, settings, fullLog);
        console.waitForEnter("Press Enter to start training...");

        reporter.printSection("Training");
        double[] startingHiddenWeights = network.getHiddenLayer().getAllWeights();
        double[] startingOutputWeights = network.getOutputLayer().getAllWeights();
        TrainingLog log = new TrainingLog(System.out, terminal, targets, settings, fullLog);

        long startTime = System.nanoTime();
        TrainingResult result = new Trainer(settings, log).train(network, inputs, targets);
        long elapsedMillis = (System.nanoTime() - startTime) / 1000000L;
        log.finish();

        reporter.printSection("Result");
        reporter.printResult(result, targets, settings, elapsedMillis);
        reporter.printSection("Learned weights");
        reporter.printWeights(network, startingHiddenWeights, startingOutputWeights);
        System.out.println();
    }

    /** Builds the network from the starting values defined at the top of this class. */
    static NeuralNetwork createNetwork() {
        return new NeuralNetwork(
                new Layer(HIDDEN_LAYER_WEIGHTS, HIDDEN_LAYER_BIAS),
                new Layer(OUTPUT_LAYER_WEIGHTS, OUTPUT_LAYER_BIAS));
    }

    /** Asks for {@code count} numbers labelled 1, 2, ..., suggesting the matching example value. */
    private static double[] readNumbers(ConsoleInput console, String label, double[] suggestions, int count) {
        double[] numbers = new double[count];
        for (int i = 0; i < count; i++) {
            Double suggestion = i < suggestions.length ? suggestions[i] : null;
            numbers[i] = console.readNumber(label + (i + 1), suggestion);
        }
        return numbers;
    }

    /** Sigmoid outputs always lie strictly between 0 and 1, so targets outside that range can't be hit. */
    private static void warnAboutUnreachableTargets(double[] targets, ConsoleReporter reporter) {
        for (int i = 0; i < targets.length; i++) {
            if (targets[i] <= 0 || targets[i] >= 1) {
                reporter.printWarning("Target for o" + (i + 1) + " is " + Numbers.plain(targets[i])
                        + ": outside (0, 1), so the network can only approach it.");
            }
        }
    }

    private static TrainingSettings readTrainingSettings(ConsoleInput console) {
        double learningRate = console.readNumber("Learning rate",
                TrainingSettings.DEFAULT_LEARNING_RATE);
        double acceptableDeviation = console.readNumber("Acceptable deviation",
                TrainingSettings.DEFAULT_ACCEPTABLE_DEVIATION);
        double epochLimit = console.readNumber("Epoch limit",
                (double) TrainingSettings.DEFAULT_EPOCH_LIMIT);
        // A decimal limit such as 10.5 means "stop once at least 10.5 epochs have run", i.e. after 11.
        return new TrainingSettings(learningRate, acceptableDeviation, (int) Math.ceil(epochLimit));
    }

    private static void printUsage(PrintStream out) {
        out.println("Single Layer Neural Network " + VERSION + " - backpropagation from scratch, in pure Java");
        out.println();
        out.println("Usage: java -jar SingleLayerNeuralNetwork.jar [options]");
        out.println();
        out.println("Options:");
        out.println("  --color      Always use colours");
        out.println("  --no-color   Never use colours (setting the NO_COLOR environment variable works too)");
        out.println("  --ascii      Draw tables with plain ASCII characters only");
        out.println("  --help, -h   Show this help and exit");
    }
}
