Syllable Segmentation
=====================

SylSeg predicts the temporal locations of syllable starts (onsets) and ends (offsets).

Input preparation
-----------------

Recordings are resampled to 16 kHz. Analysis uses a 400-sample window (25 ms) and a 320-sample hop (20 ms). Manual onset and offset annotations are projected onto the frame sequence as separate binary targets. Silent intervals do not generate boundary labels.

.. figure:: _static/images/annotations.png
   :width: 90%
   :align: center
   :alt: Annotations

   Manuscript Figure 1: manually annotated random-condition spectrogram. Green denotes onset and orange denotes offset.

Segmentation example
--------------------

.. figure:: _static/images/segmentation.png
   :width: 90%
   :align: center
   :alt: Segmentation

   Manuscript Figure 3: random speech (a) and simple repetition (b), using the Whisper-only configuration.

The model produces separate onset and offset probability sequences. The exact inference thresholds and post-processing interface will be documented after the implementation is reviewed.
