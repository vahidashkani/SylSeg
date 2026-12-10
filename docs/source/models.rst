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
