Quick Start
===========

The repository provides an inference script for detecting syllable onset and
offset times.


Prepare your inputs
-------------------

* Download the trained weights as described in the repository's checkpoints folder.
* Use WAV filenames such as ``sub-01_run-01_trial-01.wav``.
* For batch inference, prepare the subject TSV with list-format values in the ``Syllable`` column.

Configure inference
-------------------

Set these paths in the ``__main__`` section of ``inference.py``:

.. code-block:: python

   WAV_FOLDER = "/path/to/subject/wav/files"
   INPUT_TSV_PATH = "/path/to/input_tsv/sub-01.tsv"
   OUTPUT_FOLDER = "/path/to/output/folder"
   CHECKPOINT = "/path/to/checkpoints/best.pth"

The script processes the WAV files listed in the TSV and saves one output row
per detected segment. Setting ``WAV_FOLDER`` to a single WAV file path returns
onset and offset borders for that file, according to the repository README.

See the `repository README <https://github.com/vahidashkani/SylSeg>`_ for details.

Related documentation
---------------------

* :doc:`tutorials`
