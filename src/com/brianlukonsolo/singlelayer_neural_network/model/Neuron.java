package com.brianlukonsolo.singlelayer_neural_network.model;

/**
 * A single artificial neuron.
 *
 * <p>A neuron multiplies each of its inputs by a weight, adds its bias, and squashes the
 * result with the {@link Sigmoid} function:
 *
 * <pre>
 *     output = sigmoid(bias + weight[0] * input[0] + weight[1] * input[1] + ...)
 * </pre>
 *
 * <p>While training, the neuron also holds its <em>delta</em>: how strongly the network's
 * total error reacts to a change in this neuron's weighted sum. Backpropagation fills the
 * delta in, and {@link #updateWeights} uses it to adjust the weights.
 */
public class Neuron {

    private final double[] weights;
    private final double bias;
    private double output;
    private double delta;

    /**
     * @param weights one weight per input this neuron receives (the array is copied)
     * @param bias    a constant added to the weighted sum; training does not change it
     */
    public Neuron(double[] weights, double bias) {
        if (weights.length == 0) {
            throw new IllegalArgumentException("A neuron needs at least one weight.");
        }
        this.weights = weights.clone();
        this.bias = bias;
    }

    /** Calculates this neuron's output for the given inputs, remembers it, and returns it. */
    public double activate(double[] inputs) {
        if (inputs.length != weights.length) {
            throw new IllegalArgumentException("This neuron has " + weights.length
                    + " weights but received " + inputs.length + " inputs.");
        }
        double weightedSum = bias;
        for (int i = 0; i < weights.length; i++) {
            weightedSum += weights[i] * inputs[i];
        }
        output = Sigmoid.apply(weightedSum);
        return output;
    }

    /**
     * Moves every weight one small step in the direction that reduces the error
     * (gradient descent).
     *
     * <p>The error gradient of a weight is {@code delta * input}, where {@code input} is the
     * value that travelled along that weight during the last forward pass.
     *
     * @param inputs       the inputs this neuron received during the last forward pass
     * @param learningRate how big a step to take
     */
    void updateWeights(double[] inputs, double learningRate) {
        for (int i = 0; i < weights.length; i++) {
            weights[i] -= learningRate * delta * inputs[i];
        }
    }

    void setDelta(double delta) {
        this.delta = delta;
    }

    /** The output from the most recent call to {@link #activate}. */
    public double getOutput() {
        return output;
    }

    /** The error signal set by the most recent backpropagation step. */
    public double getDelta() {
        return delta;
    }

    /** The weight this neuron gives to input number {@code index} (counting from 0). */
    public double getWeight(int index) {
        return weights[index];
    }

    /** A copy of all this neuron's weights. */
    public double[] getWeights() {
        return weights.clone();
    }

    /** How many inputs this neuron expects. */
    public int getInputCount() {
        return weights.length;
    }

    public double getBias() {
        return bias;
    }
}
