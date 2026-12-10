SylSeg Documentation
====================

**SylSeg: Syllable Segmentation with Foundation Models**

SylSeg is a research-oriented toolbox for automatic syllable-level speech
segmentation using deep learning, foundation models, and signal processing.
It estimates syllable onset and offset events independently rather than
transcribing speech.

.. toctree::
   :maxdepth: 1
   :caption: Contents

   installation
   Quick start tutorial <quickstart>
   segmentation
   identification
   Real-time Processing <realtime>
   visualization
   Model and Performance <models>
   Module and Function Reference <api>

About SylSeg
------------

* :doc:`introduction` — motivation and research scope.
* :doc:`architecture` — feature representation and temporal modeling.
* :doc:`evaluation` — datasets, metrics and reported results.

Research and citation
---------------------

* :doc:`citation`
* :doc:`contributors`
* :doc:`acknowledgements`
* :doc:`changelog`

`Source code on GitHub <https://github.com/vahidashkani/SylSeg>`_

html_theme_options = {
    "navigation_depth": 4,
    "collapse_navigation": True,
    "titles_only": False,
}