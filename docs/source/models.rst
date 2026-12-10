Models and Feature Extraction
=============================

Three feature streams are evaluated:

* **W (Whisper):** log-Mel input to a pretrained speech encoder.
* **H (HuBERT):** raw waveform input to a pretrained speech encoder.
* **S (Mel-spectrogram):** conventional acoustic features with delta and delta-delta derivatives, projected into the shared embedding space.

The seven configurations are W, H, S, W+H, W+S, H+S and W+H+S. All use the same downstream prediction design. Whisper alone achieved the best reported results. Exact checkpoint identifiers and preprocessing implementation details require verification against the code.

References
----------

* `Whisper (Radford et al., 2023) <https://proceedings.mlr.press/v202/radford23a.html>`_
* `HuBERT (Hsu et al., 2021) <https://doi.org/10.1109/TASLP.2021.3122291>`_


Related documentation
---------------------

* :doc:`architecture`
* :doc:`evaluation`


Pretrained checkpoints
----------------------

The packaged inference uses the Whisper-based model. Checkpoints are hosted
in the `Hugging Face repository <https://huggingface.co/vahidashkanichenarlog/segmentation>`_.
Versions follow ``YYYYMMDD/best_syl_YYYYMMDD.pth``. The default is ``20260701``.

.. code-block:: python

   import sylseg

   print(sylseg.list_checkpoint_versions())
   path = sylseg.download_checkpoint(version="20260701")
   cached = sylseg.download_checkpoint(version="20260701", local_files_only=True)

Use ``version="latest"`` to discover the newest dated checkpoint online.
Cache-only mode requires an exact version (or the default). The cache is
managed by Hugging Face; the checkpoint is not included in the pip package.
Future checkpoints must remain compatible with the packaged model architecture.
