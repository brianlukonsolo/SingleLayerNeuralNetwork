package com.brianlukonsolo.singlelayer_neural_network.model;

/**
 * A feed-forward neural network with one hidden layer:
 *
 * <pre>
 *     inputs --> hidden layer --> output layer --> outputs
 * </pre>
 *
 * <p>It learns with backpropagation. After a forward pass it works out how much each neuron
 * contributed to the error (its <em>delta</em>), then nudges every weight to reduce that error.
 */
public class NeuralNetwork {

    private final Layer hiddenLayer;
    private final Layer outputLayer;

    public NeuralNetwork(Layer hiddenLayer, Layer outputLayer) {
        if (outputLayer.getInputCount() != hiddenLayer.size()) {
            throw new IllegalArgumentException("Each output neuron needs one weight per hidden neuron ("
                    + hiddenLayer.size() + "), but has " + outputLayer.getInputCount() + ".");
        }
        this.hiddenLayer = hiddenLayer;
        this.outputLayer = outputLayer;
    }

    /** Forward pass: runs the inputs through the hidden layer, then through the output layer. */
    public double[] feedForward(double[] inputs) {
        double[] hiddenOutputs = hiddenLayer.activate(inputs);
        return outputLayer.activate(hiddenOutputs);
    }

    /**
     * One round of learning from a single example: a forward pass, then backpropagation of
     * the error, then a gradient-descent update of every weight.
     *
     * <p>All deltas are calculated before any weight changes, so the whole update is based on
     * the same snapshot of the network.
     *
     * @param inputs       the example's input values
     * @param targets      the outputs the network should learn to produce for those inputs
     * @param learningRate how big a step each weight takes
     */
    public void backpropagate(double[] inputs, double[] targets, double learningRate) {
        if (targets.length != outputLayer.size()) {
            throw new IllegalArgumentException("Expected " + outputLayer.size()
                    + " target outputs but received " + targets.length + ".");
        }
        feedForward(inputs);
        calculateOutputDeltas(targets);
        calculateHiddenDeltas();
        outputLayer.updateWeights(hiddenLayer.getOutputs(), learningRate);
        hiddenLayer.updateWeights(inputs, learningRate);
    }

    /**
     * Output neuron delta = (output - target) * sigmoid'(output).
     *
     * <p>The first factor is how far off the neuron is; the second is how sensitive its output
     * is to a change in its weighted sum.
     */
    private void calculateOutputDeltas(double[] targets) {
        for (int o = 0; o < outputLayer.size(); o++) {
            Neuron neuron = outputLayer.getNeuron(o);
            double error = neuron.getOutput() - targets[o];
            neuron.setDelta(error * Sigmoid.derivativeFromOutput(neuron.getOutput()));
        }
    }

    /**
     * Hidden neuron delta = (sum of outputDelta * connectingWeight over every output neuron)
     * * sigmoid'(output).
     *
     * <p>A hidden neuron shares the blame for the error of every output neuron it feeds, in
     * proportion to the weight of that connection.
     */
    private void calculateHiddenDeltas() {
        for (int h = 0; h < hiddenLayer.size(); h++) {
            double errorFromOutputs = 0.0;
            for (Neuron outputNeuron : outputLayer.getNeurons()) {
                errorFromOutputs += outputNeuron.getDelta() * outputNeuron.getWeight(h);
            }
            Neuron hiddenNeuron = hiddenLayer.getNeuron(h);
            hiddenNeuron.setDelta(errorFromOutputs * Sigmoid.derivativeFromOutput(hiddenNeuron.getOutput()));
        }
    }

    /** How many input values the network expects. */
    public int getInputCount() {
        return hiddenLayer.getInputCount();
    }

    /** How many output values the network produces. */
    public int getOutputCount() {
        return outputLayer.size();
    }

    public Layer getHiddenLayer() {
        return hiddenLayer;
    }

    public Layer getOutputLayer() {
        return outputLayer;
    }
}
