:orphan:

SylSeg Architecture
===================

The framework comprises feature representation, temporal modeling and independent boundary prediction.

.. figure:: _static/images/architecture.png
   :width: 90%
   :align: center
   :alt: Architecture

   Manuscript Figure 2: overall architecture (a), feature representation block (b), and evaluated configurations (c).

Feature representation
----------------------

Adapters project the last three encoder-layer representations into a shared 120-dimensional space. Each adapter uses a fully connected layer, LeakyReLU and normalization. Trainable softmax weights combine the adapted layers.

Fusion and temporal modeling
----------------------------

Selected streams are concatenated along the feature dimension. The convolutional module uses two one-dimensional layers with kernel sizes 5 and 3, GELU, batch normalization and 20% dropout. A single-layer LSTM with 64 hidden units models temporal dependencies.

Prediction and training
-----------------------

Two independent single-unit prediction heads estimate onset and offset probabilities. Pretrained encoders remain frozen. Adapters and downstream layers are optimized using AdamW, batch size one, gradient accumulation over four iterations, up to 1000 epochs, early stopping and learning-rate reduction on validation plateaus. The objective combines binary cross-entropy and soft Dice losses. The manuscript does not specify a usable numerical initial learning rate in its text.
