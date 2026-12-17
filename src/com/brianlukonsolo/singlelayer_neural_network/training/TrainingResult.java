package com.brianlukonsolo.singlelayer_neural_network.training;

/**
 * What happened during a training run.
 */
public final class TrainingResult {

    private final boolean successful;
    private final int epochs;
    private final double[] finalOutputs;
    private final double finalError;

    TrainingResult(boolean successful, int epochs, double[] finalOutputs, double finalError) {
        this.successful = successful;
        this.epochs = epochs;
        this.finalOutputs = finalOutputs.clone();
        this.finalError = finalError;
    }

    /** True if every output ended within the acceptable deviation of its target. */
    public boolean isSuccessful() {
        return successful;
    }

    /** How many epochs (rounds of weight updates) were performed. */
    public int getEpochs() {
        return epochs;
    }

    /** The network's outputs with its final weights. */
    public double[] getFinalOutputs() {
        return finalOutputs.clone();
    }

    /** The total error of the final outputs; see {@link Trainer#totalError}. */
    public double getFinalError() {
        return finalError;
    }
}
