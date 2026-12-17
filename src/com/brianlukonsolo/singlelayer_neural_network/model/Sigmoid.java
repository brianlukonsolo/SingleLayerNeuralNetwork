package com.brianlukonsolo.singlelayer_neural_network.model;

/**
 * The sigmoid (logistic) activation function used by every neuron.
 *
 * <p>It squashes any number into the open range (0, 1). That is why a network built from
 * sigmoid neurons can only produce outputs strictly between 0 and 1.
 */
public final class Sigmoid {

    private Sigmoid() {
        // Static helpers only.
    }

    /** Returns {@code 1 / (1 + e^-x)}. */
    public static double apply(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    /**
     * Returns the slope of the sigmoid at the point where it produced {@code output}.
     *
     * <p>The sigmoid's derivative can be written in terms of its own output:
     * {@code sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))}. Backpropagation already knows
     * every neuron's output, so this is the convenient form.
     */
    public static double derivativeFromOutput(double output) {
        return output * (1.0 - output);
    }
}
