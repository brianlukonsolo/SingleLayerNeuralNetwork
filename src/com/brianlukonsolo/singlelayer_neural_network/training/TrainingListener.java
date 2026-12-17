package com.brianlukonsolo.singlelayer_neural_network.training;

import com.brianlukonsolo.singlelayer_neural_network.model.NeuralNetwork;

/**
 * Receives progress updates while a {@link Trainer} runs, for example to print them.
 */
public interface TrainingListener {

    /** A listener that ignores every update. */
    TrainingListener SILENT = (epoch, network, outputs, totalError) -> { };

    /**
     * Called once with epoch 0 for the untrained starting point, then once after every epoch.
     *
     * @param epoch      the epoch that just finished (0 means "before any training")
     * @param network    the network, with its weights as they are now
     * @param outputs    the network's outputs with those weights
     * @param totalError the total error of those outputs; see {@link Trainer#totalError}
     */
    void onEpoch(int epoch, NeuralNetwork network, double[] outputs, double totalError);
}
