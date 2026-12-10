:orphan:

Performance and Evaluation
==========================

Datasets
--------

Dataset 1 includes twelve neurotypical adults producing isolated repetitions, randomized syllable sequences and words. Evaluation uses leave-one-subject-out cross-validation. Dataset 2 includes eleven neurotypical adults producing sequences of eleven numerical cues (numbers 1–5); it was held out from training, validation and tuning.

Metrics
-------

Exact onset count accuracy measures the percentage of recordings with matching predicted and reference onset counts, averaged across subjects. Temporal MAE is computed on recordings with identical boundary counts, averaging onset and offset errors. F1 uses a 20 ms matching tolerance and averages onset and offset scores.

.. math::

   F_1 = \frac{2TP}{2TP+FP+FN}

Across-subject results
----------------------

.. list-table:: Reported Whisper-only results
   :header-rows: 1

   * - Metric
     - Dataset 1
     - Dataset 2
   * - Exact onset count
     - 95.4%
     - 83.1%
   * - Temporal MAE
     - 11.14 ms
     - 24.38 ms
   * - Mean F1
     - 0.959
     - 0.606

.. figure:: _static/images/performance.png
   :width: 90%
   :align: center
   :alt: Performance

   Manuscript Figure 4: across-subject comparison of seven configurations.

Independent dataset results
---------------------------

.. figure:: _static/images/generalization.png
   :width: 90%
   :align: center
   :alt: Generalization

   Manuscript Figure 5: independent-dataset comparison.

Whisper alone achieved the best reported results in both evaluations. The lower independent-dataset F1 highlights the remaining generalization challenge. These results are research estimates, not guaranteed accuracy.
