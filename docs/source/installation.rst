Installation
============

SylSeg requires Python 3.10 or newer. A virtual environment is recommended.

Install the development version
-------------------------------

.. code-block:: bash

   python -m venv sylseg_env
   source sylseg_env/bin/activate
   python -m pip install --upgrade pip
   python -m pip install "git+https://github.com/vahidashkani/SylSeg.git@dev"

On Windows, activate with ``sylseg_env\Scripts\activate``. The development
branch must contain the package configuration before this command works.

Install from PyPI (planned)
---------------------------

After the public release, installation will be available using:

.. code-block:: bash

   python -m pip install sylseg

This command is not yet a verified public release.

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
