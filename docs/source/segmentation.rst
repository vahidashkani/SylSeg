Syllable Segmentation
=====================

SylSeg predicts the temporal locations of syllable starts (onsets)
and ends (offsets).

Dataset preparation
-------------------

Before running the segmentation code, make sure that:

- Checkpoints are downloaded automatically unless a local checkpoint is supplied.
  See :doc:`models`.

- Your WAV files follow this naming format:
  ``sub-01_run-01_trial-01.wav``.

- Your input ``.tsv`` file follows the required format.
  The ``syllable`` column must contain values in list format.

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
sequences. The onset and offset thresholds select above-threshold probability regions.
The merge distance controls alignment of nearby onset and offset borders
before temporal ordering is enforced. See :doc:`configuration`.

Python inference API
--------------------

For a single WAV, use ``process_subject(WAV_FOLDER="recording.wav")``.
It returns onset and offset arrays in seconds and does not save a TSV.

For batch processing:

.. code-block:: python

   from sylseg import process_subject

   results = process_subject(
       WAV_FOLDER="/path/to/wavs",
       INPUT_TSV_PATH="/path/to/sub-01.tsv",
       OUTPUT_FOLDER="/path/to/results",
       MODEL_VERSION="20260701",
   )

The TSV requires columns ``subject``, ``run``, ``trial``, ``syllable`` and
``wav_file`` and must contain exactly one subject. Use list-formatted labels
such as ``["pa", "ta"]``. The WAV filename is resolved relative to the WAV
folder. Batch mode returns a DataFrame and writes a subject-named TSV with
one row per detected segment. Labels are supplied by the input, not predicted
by the segmentation model.

Offline configuration
---------------------

.. code-block:: bash

   sylseg-config --offline

.. code-block:: python

   from sylseg import process_subject, OfflineConfig

   config = OfflineConfig.from_yaml("offline.yaml")
   onsets, offsets = process_subject(WAV_FOLDER="recording.wav", config=config)

The same configuration can be passed to batch inference. The ``config``
argument also accepts a YAML path directly.
