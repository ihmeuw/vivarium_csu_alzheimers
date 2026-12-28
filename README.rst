===============================
vivarium_csu_alzheimers
===============================

Vivarium simulation model for the vivarium_csu_alzheimers project.

.. contents::
   :depth: 1

Installation
------------

You will need ``conda`` to install all of this repository's requirements.
We recommend installing `Miniforge <https://github.com/conda-forge/miniforge>`_.

Once you have conda installed, you should open up your normal shell
(if you're on linux or OSX) or the ``git bash`` shell if you're on windows.

You'll then clone this repository and make the necessary environments.
The first step is to clone the repo::

  :~$ git clone https://github.com/ihmeuw/vivarium_csu_alzheimers.git
  ...git will copy the repository from github and place it in your current directory...
  :~$ cd vivarium_csu_alzheimers

If you downloaded this repository as a zip file from Zenodo, unzip it and
``cd`` into the unzipped folder instead of cloning it.

Users outside IHME should create the environment as described in
`Installation for External Users`_. `Installation for IHME Users`_ describes
the options for development on the IHME cluster.

Installation for External Users
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To help with running this model after completion, we also have archival "lock" files, which are text
descriptions of which packages (with which exact versions) are part of the environment. This allows
us to rerun an older model, built on prior versions of software packages. These files are tracked
in this git repository. The main disadvantage of the lock files is that they could stop working
over time if packages are removed from the conda (or PyPI) package repositories. We primarily use
conda-forge, which avoids removing packages "if possible."

Because certain packages we use can only be installed with pip and not with conda, there are a few
steps to the process of creating an environment using these files::

  ...Create a conda environment with Python and git-lfs...
  :~$ conda create --name vivarium_csu_alzheimers -c conda-forge python=3.11.18 git-lfs
  ...Activate the conda environment...
  :~$ conda activate vivarium_csu_alzheimers
  ...Install the pip packages...
  (vivarium_csu_alzheimers) :~$ pip install -r vivarium_csu_alzheimers_lock_pip.txt
  (vivarium_csu_alzheimers) :~$ pip install -e .

On 64-bit Linux you may replace the first command with
``conda create --name vivarium_csu_alzheimers --file vivarium_csu_alzheimers_lock_conda.txt``
to match the archiving environment exactly.

This was written in December of 2026.

Installation for IHME Users
~~~~~~~~~~~~~~~~~~~~~~~~~~~

There are two environment options: a **local conda environment** (for personal machines)
or a **shared environment on the cluster** with a lightweight venv wrapper.

To create or update an environment, use ``source environment.sh``. This will
automatically create the environment if it doesn't exist, or update it if it
is stale.

**Local conda environment** (default)::

  :~$ source environment.sh
  ...creates/activates the simulation conda environment...
  :~$ source environment.sh -t artifact
  ...creates/activates the artifact conda environment...

To deactivate a local conda environment, run ``conda deactivate``.

**Shared environment on the cluster** (recommended for cluster development)::

  :~$ source environment.sh -s
  ...creates/activates a venv overlay on the shared simulation environment...
  :~$ source environment.sh -s -t artifact
  ...creates/activates a venv overlay on the shared artifact environment...

To deactivate a shared cluster environment, run ``deactivate``.

Additional options are available; pass the ``-h`` flag to see them
(e.g. ``-f`` to force a rebuild, ``-l`` to install git lfs).

Alternatively, users can manually create conda environments as follows::

  :~$ conda create --name=vivarium_csu_alzheimers_simulation python=3.11 git git-lfs
  ...conda will download python and base dependencies...
  :~$ conda activate vivarium_csu_alzheimers_simulation
  (vivarium_csu_alzheimers_simulation) :~$ pip install -e .[dev]
  ...pip will install vivarium and other requirements...
  (vivarium_csu_alzheimers_simulation) :~$ conda deactivate
  :~$ conda create --name=vivarium_csu_alzheimers_artifact python=3.11 git git-lfs
  ...conda will download python and base dependencies...
  :~$ conda activate vivarium_csu_alzheimers_artifact
  (vivarium_csu_alzheimers_artifact) :~$ pip install -e .[data]
  ...pip will install vivarium and other requirements...

Supported Python versions: 3.11

Note the ``-e`` flag that follows pip install. This will install the python
package in-place, which is important for making the model specifications later.

Notes for All Users
~~~~~~~~~~~~~~~~~~~

Cloning the repository should take a fair bit of time as git must fetch
the data artifact associated with the demo (several GB of data) from the
large file system storage (``git-lfs``). **If your clone works quickly,
you are likely only retrieving the checksum file that github holds onto,
and your simulations will fail.** If you are only retrieving checksum
files you can explicitly pull the data by executing ``git-lfs pull``.

Vivarium uses the Hierarchical Data Format (HDF) as the backing storage
for the data artifacts that supply data to the simulation. You may not have
the needed libraries on your system to interact with these files, and this is
not something that can be specified and installed with the rest of the package's
dependencies via ``pip``. If you encounter HDF5-related errors, you should
install hdf tooling from within your environment like so::

  (<your environment>) :~$ conda install hdf5

The environment name in parentheses that precedes your shell prompt will probably
show up by default, though it may not.  It's just a visual reminder that you
are installing and running things in an isolated programming environment
so it doesn't conflict with other source code and libraries on your
system.

Reproducing the Archived Model
------------------------------

This model has two archived versions.

**Phase 2 (model 16.0, results from November 2026).** This version. To
reproduce it, create the environment from the lock files as described in
`Installation for External Users`_ and run the simulation as
described in `Running Simulations`_. The artifacts used for the final runs
are in ``src/vivarium_csu_alzheimers/artifacts``.

**Phase 1.** The phase 1 results were produced before this model was migrated
onto the vivarium-suite framework packages, and that version cannot be installed
alongside the current one: the old ``vivarium`` distribution and the current
``vivarium-engine`` both own the ``vivarium`` namespace.

To reproduce it, use the `Archiving release
<https://github.com/ihmeuw/vivarium_csu_alzheimers/releases/tag/Archiving>`_, which
carries that version of the code together with the conda and pip lock files
describing the exact environment it ran in.

Usage
-----

You'll find six directories inside the main
``src/vivarium_csu_alzheimers`` package directory:

- ``artifacts``

  This directory contains all input data used to run the simulations.
  You can open these files and examine the input data using the vivarium
  artifact tools.  A tutorial can be found at https://vivarium.readthedocs.io/en/latest/tutorials/artifact.html#reading-data

- ``components``

  This directory is for Python modules containing custom components for
  the vivarium_csu_alzheimers project. You should work with the
  engineering staff to help scope out what you need and get them built.

- ``data``

  If you have **small scale** external data for use in your sim or in your
  results processing, it can live here. This is almost certainly not the right
  place for data, so make sure there's not a better place to put it first.

- ``model_specifications``

  This directory should hold all model specifications and branch files
  associated with the project.

- ``results_processing``

  Any post-processing and analysis code or notebooks you write should be
  stored in this directory.

- ``tools``

  This directory hold Python files used to run scripts used to prepare input
  data or process outputs.


Running Simulations
-------------------

Before running a simulation, you should have a model specification file.
A model specification is a complete description of a vivarium model in
a yaml format.  An example model specification is provided with this repository
in the ``model_specifications`` directory.

With this model specification file and your conda environment active, you can then run simulations by, e.g.::

   (vivarium_csu_alzheimers_simulation) :~$ simulate run -v /<REPO_INSTALLATION_DIRECTORY>/vivarium_csu_alzheimers/src/vivarium_csu_alzheimers/model_specifications/model_spec.yaml

The ``-v`` flag will log verbosely, so you will get log messages every time
step. For more ways to run simulations, see the tutorials at
https://vivarium.readthedocs.io/en/latest/tutorials/running_a_simulation/index.html
and https://vivarium.readthedocs.io/en/latest/tutorials/exploration.html
