Quick Start
===========

After :doc:`installation`, process a single recording using the Python API:

.. code-block:: python

   from sylseg import process_subject, OfflineConfig

   config = OfflineConfig(model_version="20260701")
   onsets, offsets = process_subject(
       WAV_FOLDER="/path/to/recording.wav",
       config=config,
   )
   print(onsets, offsets)

The returned NumPy arrays contain boundary times in seconds. Single-file
mode does not write output files.

For a subject directory and annotation TSV, see :doc:`segmentation`.

Online WAV replay
-----------------

.. code-block:: bash

   sylseg-config --online
   python -m sylseg.online_inference --config online.yaml --wav recording.wav --model-version 20260701 --expected-syllables 11

Use a 16 kHz mono PCM16 WAV and replace 11 with the expected number of
syllables in your trial. See :doc:`realtime` for calibration and live recording.

Related documentation
---------------------

* :doc:`models`
* :doc:`api`

To load offline settings from a file, run ``sylseg-config --offline``
and use ``OfflineConfig.from_yaml("offline.yaml")`` in the example above.
See :doc:`configuration`.
