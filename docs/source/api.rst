API Reference
=============

.. py:function:: sylseg.process_subject(WAV_FOLDER, INPUT_TSV_PATH=None, OUTPUT_FOLDER=None, CHECKPOINT=None, MODEL_VERSION=None, LOCAL_FILES_ONLY=False)

   Run offline segmentation. ``WAV_FOLDER`` accepts a WAV file or directory.
   Directory mode requires an input TSV and output folder. ``CHECKPOINT``
   overrides automatic retrieval. ``MODEL_VERSION`` selects a dated version
   or ``latest``. ``LOCAL_FILES_ONLY`` restricts SylSeg checkpoint retrieval
   to the cache, not separate Whisper resources. Returns two NumPy arrays
   for a single file or a pandas DataFrame for batch processing.

.. py:function:: sylseg.download_checkpoint(cache_dir=None, local_files_only=False, *, version=None)

   Return the local path to a downloaded or cached checkpoint. The default
   version is ``20260701``. Use an exact version with cache-only mode.

.. py:function:: sylseg.list_checkpoint_versions()

   Query Hugging Face and return available dated versions, newest first.
   Requires network access.

.. py:data:: sylseg.DEFAULT_MODEL_VERSION

   Default checkpoint version: ``20260701``.

Online command-line interface
-----------------------------

.. code-block:: bash

   python -m sylseg.online_inference --help

Options include ``--wav``, ``--checkpoint``, ``--model-version``,
``--local-files-only``, ``--rms-threshold``, ``--expected-syllables`` and
``--self-test``. See :doc:`realtime` for usage.
