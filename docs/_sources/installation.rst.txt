.. _installation:

Installation guide
==================

Python version supported : 3.12 | 3.13 | 3.14

The suggested way to install the `Friedkin-Johnsen` package is via `pip`:

.. code-block:: bash

  git clone https://github.com/Stefano-913/friedkin_johnsen.git
  cd friedkin_johnsen
  python -m pip install .

For development, it's recommended to use the `--editable` flag alogside the
`dev` requirements instead:

.. code-block:: bash

  pip install -r requirements_dev.txt
  python -m pip install --editable
