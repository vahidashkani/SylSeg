Installation
============

SylSeg requires Python 3.10 or newer. A virtual environment is recommended.

Dependencies
------------

The required dependencies to use the software are:

* python >= 3.10
* setuptools >= 77 (build dependency)
* wheel (build dependency)
* PyYAML >= 6.0
* torch >= 2.7.1
* torchaudio >= 2.7.1
* transformers >= 4.53.3
* numpy >= 2.2.6
* pandas >= 2.3.3
* soundfile >= 0.13.1
* matplotlib >= 3.10.8
* scipy >= 1.15.3
* huggingface-hub >= 0.33.0
* sounddevice >= 0.5.0
* webrtcvad-wheels >= 2.0.14
* openpyxl >= 3.1.5

All required Python package dependencies are automatically
installed when installing SylSeg through pip.

Install from PyPI
-----------------

.. code-block:: bash

   python -m venv sylseg_env
   source sylseg_env/bin/activate
   python -m pip install --upgrade pip
   python -m pip install sylseg

On Windows, activate with ``sylseg_env\Scripts\activate``.

To upgrade an existing installation:

.. code-block:: bash

   python -m pip install --upgrade sylseg

Install the development version
-------------------------------

.. code-block:: bash

   python -m pip install "git+https://github.com/vahidashkani/SylSeg.git@dev"

Install for developers
----------------------

.. code-block:: bash

   git clone -b dev https://github.com/vahidashkani/SylSeg.git
   cd SylSeg
   python -m pip install -e .
   python -m pip check

Dependencies are installed from ``pyproject.toml``. Live recording requires
microphone permission and a working PortAudio installation; on Linux the
system PortAudio library may need to be installed separately.

Model weights
-------------

Weights are hosted on Hugging Face rather than bundled in the package.
The first inference may require internet access. See :doc:`models` for
checkpoint selection and caching. Offline inference also loads Whisper
resources separately.

Verify installation
-------------------

.. code-block:: bash

   python -c "import sylseg; print(sylseg.__version__)"
   python -m sylseg.online_inference --self-test

Generate configuration files
----------------------------

.. code-block:: bash

   sylseg-config --offline
   sylseg-config --online

These commands copy packaged templates into the current directory. See
:doc:`configuration` for custom paths and all parameters.
