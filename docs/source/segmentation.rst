Syllable Segmentation
=====================

SylSeg predicts the temporal locations of syllable starts (onsets)
and ends (offsets).

Dataset preparation
-------------------

Before running the segmentation code, make sure that:

- You have downloaded the latest trained model weights and placed
  them in the ``checkpoints`` folder. For more information, see
  the ``checkpoints`` folder in the `repository README <https://github.com/vahidashkani/SylSeg>`_ repository.

- Your WAV files follow this naming format:
  ``sub-01_run-01_trial-01.wav``.

- Your input ``.tsv`` file follows the required format.
  The ``Syllable`` column must contain values in list format.

.. figure:: _static/images/dataset_template.png
   :width: 60%
   :align: center
   :alt: Annotations

Input preparation
-----------------

Recordings are resampled to 16 kHz. Analysis uses a 400-sample
window (25 ms) and a 320-sample hop (20 ms). Manual onset and
offset annotations are projected onto the frame sequence as
separate binary targets. Silent intervals do not generate
boundary labels.

.. figure:: _static/images/annotations.png
   :width: 60%
   :align: center
   :alt: Annotations

   Manuscript Figure 1: Manually annotated random-condition
   spectrogram. Green denotes onset and orange denotes offset.


Segmentation example
--------------------

.. figure:: _static/images/segmentation.png
   :width: 60%
   :align: center
   :alt: Segmentation

   Manuscript Figure 3: Random speech (a) and simple repetition
   (b), using the Whisper-only configuration.

The model produces separate onset and offset probability
sequences. The exact inference thresholds and post-processing
interface will be documented after the implementation is reviewed.