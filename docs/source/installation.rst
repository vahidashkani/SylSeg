Installation
============

Dependencies
------------
The required dependencies to use the software are:

- python >= 3.10
- torch >= 2.7.1
- torchaudio >= 2.7.1
- transformers >= 4.53.3
- numpy >= 2.2.6
- pandas >= 2.3.3
- soundfile >= 0.13.1
- matplotlib >= 3.10.8
- scipy >= 1.15.3

Install over pip
----------------
This section is currently under development.

Install for developers
----------------------

Alternatively, developers can fork or clone the `SylSeg GitHub
repository <https://github.com/vahidashkani/SylSeg/>`_ to a
desired location on their local machine.

1. Clone the repository:

   .. code-block:: bash

      git clone https://github.com/vahidashkani/SylSeg.git
      cd SylSeg

2. Create and activate a virtual environment (recommended):

   .. code-block:: bash

      python -m venv sylseg_env
      source sylseg_env/bin/activate

3. Install the required Python dependencies:

   .. code-block:: bash

      pip install torch==2.7.1 torchaudio==2.7.1
      pip install transformers numpy pandas soundfile

4. Add SylSeg to your Python path by including the following
   line in your shell startup file (e.g., ``~/.bashrc``,
   ``~/.bash_profile``, or ``~/.zshrc``):

   .. code-block:: bash

      export PYTHONPATH="/DIR/SylSeg:${PYTHONPATH}"

   Replace ``/DIR`` with the absolute path to the directory
   containing the cloned SylSeg repository.

.. note::

   Python 3.10 is recommended. Using a dedicated virtual
   environment helps avoid dependency conflicts with other
   Python packages.



Related documentation
---------------------

* :doc:`troubleshooting`
