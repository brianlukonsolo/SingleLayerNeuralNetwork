package com.brianlukonsolo.singlelayer_neural_network.training;

import com.brianlukonsolo.singlelayer_neural_network.model.NeuralNetwork;

/**
 * Trains a {@link NeuralNetwork} on one example, epoch after epoch, until every output is
 * close enough to its target or the epoch limit is reached.
 */
public class Trainer {

    private final TrainingSettings settings;
    private final TrainingListener listener;

    public Trainer(TrainingSettings settings, TrainingListener listener) {
        this.settings = settings;
        this.listener = listener;
    }

    /**
     * Runs the training loop.
     *
     * @param network the network to train; its weights are updated in place
     * @param inputs  the input values to learn from
     * @param targets the outputs the network should learn to produce for those inputs
     * @return how training went, including the outputs of the final weights
     */
    public TrainingResult train(NeuralNetwork network, double[] inputs, double[] targets) {
        if (targets.length != network.getOutputCount()) {
            throw new IllegalArgumentException("Expected " + network.getOutputCount()
                    + " target outputs but received " + targets.length + ".");
        }

        double[] outputs = network.feedForward(inputs);
        listener.onEpoch(0, network, outputs, totalError(outputs, targets));

        int epoch = 0;
        while (!isWithinDeviation(outputs, targets) && epoch < settings.getEpochLimit()) {
            epoch++;
            network.backpropagate(inputs, targets, settings.getLearningRate());
            outputs = network.feedForward(inputs);
            listener.onEpoch(epoch, network, outputs, totalError(outputs, targets));
        }

        return new TrainingResult(isWithinDeviation(outputs, targets), epoch, outputs, totalError(outputs, targets));
    }

    /** True if every output is strictly within the acceptable deviation of its target. */
    private boolean isWithinDeviation(double[] outputs, double[] targets) {
        for (int i = 0; i < outputs.length; i++) {
            if (Math.abs(outputs[i] - targets[i]) >= settings.getAcceptableDeviation()) {
                return false;
            }
        }
        return true;
    }

    /**
     * The error the network tries to minimise: the sum of {@code 1/2 * (target - output)^2}
     * over all outputs. It is 0 when every output hits its target exactly.
     */
    public static double totalError(double[] outputs, double[] targets) {
        double total = 0.0;
        for (int i = 0; i < outputs.length; i++) {
            double difference = targets[i] - outputs[i];
            total += 0.5 * difference * difference;
        }
        return total;
    }
}
