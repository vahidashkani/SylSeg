Quick Start
===========

After :doc:`installation`, process a single recording using the Python API:

.. code-block:: python

   from sylseg import process_subject

   onsets, offsets = process_subject(
       WAV_FOLDER="/path/to/recording.wav",
       MODEL_VERSION="20260701",
   )
   print(onsets, offsets)

The returned NumPy arrays contain boundary times in seconds. Single-file
mode does not write output files.

For a subject directory and annotation TSV, see :doc:`segmentation`.

Online WAV replay
-----------------

.. code-block:: bash

   python -m sylseg.online_inference --wav recording.wav --model-version 20260701 --expected-syllables 11

Use a 16 kHz mono PCM16 WAV and replace 11 with the expected number of
syllables in your trial. See :doc:`realtime` for calibration and live recording.

Related documentation
---------------------

* :doc:`models`
* :doc:`api`
