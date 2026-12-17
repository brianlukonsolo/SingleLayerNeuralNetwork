package com.brianlukonsolo.singlelayer_neural_network.model;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * A column of neurons. Every neuron in a layer receives the same inputs, and the layer's
 * output is the list of its neurons' outputs.
 */
public class Layer {

    private final List<Neuron> neurons;
    private final double bias;

    /**
     * Creates one neuron for each row of {@code weights}.
     *
     * @param weights {@code weights[n][i]} is the weight that neuron {@code n} gives to input {@code i}
     * @param bias    the bias shared by every neuron in this layer
     */
    public Layer(double[][] weights, double bias) {
        if (weights.length == 0) {
            throw new IllegalArgumentException("A layer needs at least one neuron.");
        }
        List<Neuron> created = new ArrayList<>();
        for (double[] neuronWeights : weights) {
            if (neuronWeights.length != weights[0].length) {
                throw new IllegalArgumentException("Every neuron in a layer must have the same number of weights.");
            }
            created.add(new Neuron(neuronWeights, bias));
        }
        this.neurons = Collections.unmodifiableList(created);
        this.bias = bias;
    }

    /** Feeds the inputs to every neuron and returns their outputs, in order. */
    public double[] activate(double[] inputs) {
        double[] outputs = new double[neurons.size()];
        for (int n = 0; n < outputs.length; n++) {
            outputs[n] = neurons.get(n).activate(inputs);
        }
        return outputs;
    }

    /** Applies gradient descent to every neuron, using the inputs from the last forward pass. */
    void updateWeights(double[] inputs, double learningRate) {
        for (Neuron neuron : neurons) {
            neuron.updateWeights(inputs, learningRate);
        }
    }

    /** The outputs from the most recent forward pass. */
    public double[] getOutputs() {
        double[] outputs = new double[neurons.size()];
        for (int n = 0; n < outputs.length; n++) {
            outputs[n] = neurons.get(n).getOutput();
        }
        return outputs;
    }

    /** Every weight in the layer: all of neuron 0's weights, then all of neuron 1's, and so on. */
    public double[] getAllWeights() {
        double[] all = new double[neurons.size() * getInputCount()];
        int next = 0;
        for (Neuron neuron : neurons) {
            for (double weight : neuron.getWeights()) {
                all[next++] = weight;
            }
        }
        return all;
    }

    /** How many neurons this layer has. */
    public int size() {
        return neurons.size();
    }

    /** How many inputs each neuron in this layer expects. */
    public int getInputCount() {
        return neurons.get(0).getInputCount();
    }

    public Neuron getNeuron(int index) {
        return neurons.get(index);
    }

    /** The neurons, in order. The list cannot be modified. */
    public List<Neuron> getNeurons() {
        return neurons;
    }

    public double getBias() {
        return bias;
    }
}
