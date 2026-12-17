package com.brianlukonsolo.singlelayer_neural_network.training;

/**
 * The knobs that control training. Instances cannot be changed once created.
 */
public final class TrainingSettings {

    /**
     * How big a step each weight takes per epoch. Deliberately large: with a single training
     * example, big steps reach the targets in far fewer epochs.
     */
    public static final double DEFAULT_LEARNING_RATE = 40.5;

    /** Training succeeds once every output is within this distance of its target. */
    public static final double DEFAULT_ACCEPTABLE_DEVIATION = 0.01;

    /** Training gives up after this many epochs. */
    public static final int DEFAULT_EPOCH_LIMIT = 10000;

    private final double learningRate;
    private final double acceptableDeviation;
    private final int epochLimit;

    /**
     * @param learningRate        how big a step each weight takes per epoch
     * @param acceptableDeviation how close every output must get to its target to count as trained
     * @param epochLimit          the maximum number of epochs before training gives up
     */
    public TrainingSettings(double learningRate, double acceptableDeviation, int epochLimit) {
        this.learningRate = learningRate;
        this.acceptableDeviation = acceptableDeviation;
        this.epochLimit = epochLimit;
    }

    /** The settings used when the user skips the advanced configuration. */
    public static TrainingSettings defaults() {
        return new TrainingSettings(DEFAULT_LEARNING_RATE, DEFAULT_ACCEPTABLE_DEVIATION, DEFAULT_EPOCH_LIMIT);
    }

    public double getLearningRate() {
        return learningRate;
    }

    public double getAcceptableDeviation() {
        return acceptableDeviation;
    }

    public int getEpochLimit() {
        return epochLimit;
    }
}
