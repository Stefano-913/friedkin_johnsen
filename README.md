# Friedkin-Johnsen opinion model

## Overview
**Friedkin_Johnsen** is a simulation project that implements the theory of continuous
opinion models (De Groot, Friedkin-Johnsen) and applies it to a given set of
matrices.

## Index
#### [Overview](#overview)
- ##### [The models](#the-models-1)
- ##### [The matrices](#the-matrices-1)
- ##### [The output](#the-output-1)
#### [Requirements](#requirements-1)
#### [Installation](#installation-1)
#### [Usage](#usage-1)
- ##### [Tolerance](#tolerance-1)
- ##### [Snapshot frequency](#snapshot-frequency-1)
- ##### [Configuration file](#configuration-file-1)
#### [Example use](#example-use-1)
- ##### [All user-provided matrices](#all-user-provided-matrices-1)
- ##### [Randomly generated matrix](#randomly-generated-matrix-1)
- ##### [Matrices in other directories](#matrices-in-other-directories-1)
#### [Directory structure](#directory-structure-1)
#### [Testing](#testing-1)
#### [Known issues](#known-issues-1)
#### [Bibliography](#bibliography-1y)
#### [Contributing](#contributing-1)
#### [License](#license-1)

---

### The models
An opinion model has as primary objective the study of the evolution of opinions in a certain population. The De Groot and Friedkin-Johnsen opinion models proposed here are both continuous (the opinions are represented with real numbers) and really close in structure, as latter can be considered an extension of the former.  

Given a set of **n** agents (sometimes called "users"), their opinions are represented by a floating number in a [0, 1] interval and each agent's opinion evolves according to the ones of its neighbours.  
Multiple topics can be analyzed simultaneously; so the vector that represents each one of a single user's opinions has **1**x**k** shape, with **k** number of topics kept track of.  
The state of the system (the entirety of all users' opinions) would hence be described by a **n**x**k** matrix and in the scope of this package the starting opinion matrix will be referred to as "prejudice".

The relationships between users, instead, are defined by an adjacency **n**x**n** matrix, which is required to be stochastic and have non-negative entries.

Turning to the models at hand:  
in a De Groot model, the evolution of an agent's opinion is simply the weighted averaging of its neighbours';  
while a Friedkin-Johnsen model considers another matrix in the system evolution: a susceptibility diagonal matrix, that determines the tendency of an agent to stick to its original opinion (or "prejudice").

The Friedkin-Johnsen model can degenerate in a De Groot model the susceptibility values provided constitute an Identity matrix.  

The choice between either models is automatic and based on the susceptibility matrix: the program always assumes a Friedkin-Johnsen model but, if the susceptibility is compatible with an Identity matrix within the input [tolerance](#tolerance-1), a De Groot model will be used instead.  
More details about the models can be found [here](https://stefano-913.github.io/friedkin_johnsen/API/opinion_models/opinion_models.html).

### The matrices

The matrices can be submitted by the user in either `.json` or `.csv` files (more on that [here](#matrix-format-input)), or they can be randomly generated from scratch according to user-defined parameters.  
The main interface for the various settings is a configuration file generated
during the program's launch ([here](#configuration-file)) that the user can fill out according to their wishes.

### The output
The output of the simulation will be provided as raw data in a `.json` file, to be
analyzed separately, and it consists of the trajectory of agents' opinions during
the simulation provided as a dictionary:

```python
    {step_of_the_simulation: opinion_vector}
```
Given that the project can run multiple simulations in parallel, the output type is a dictionary of dictionaries (first key being the simulation index, second being the simulated step).

```python
{
  simulation_0:  
     {step0_of_simulation0: opinion_vector,
      step1_of_simulation0: opinion_vector},
  
  simulation_1:  
     {step0_of_simulation1: opinion_vector,
      step1_of_simulation1: opinion_vector}
}
```
Below, as a concrete example, the results of two simulations produced in a run: 
in a given run the matrices always share the number of users and of topics (respectively 3 and 2 in this case) and here they were randomly generated, so their results differ significantly.

```python
{
    "0": {
        "0": [
                [ 0.6927028372102317, 0.16771517827715882 ],
                [ 0.51396287725356, 0.2308261320014971 ],
                [ 0.8436330025832579, 0.36580901536056515 ]
             ],
        "20": [
                 [ 0.687796397486623, 0.21474903177796656 ],
                 [ 0.6278102144800843, 0.2544169021742767 ],
                 [ 0.7329652472402154, 0.3011163582484242 ]
              ],
        "28": [
                 [ 0.6877964031073315, 0.21474902211149766 ],
                 [ 0.6278102226093688, 0.2544168906882672 ],
                 [ 0.7329652525480417, 0.3011163458770536 ]
              ]
    },
    "1": {
        "0": [
                [ 0.8892418954823958, 0.6042930166293335 ],
                [ 0.6819352324504101, 0.539679670445615 ],
                [ 0.47978860183101724, 0.3295814982197379 ]
             ],
        "20": [
                 [ 0.7352784634170416, 0.5251685579056414 ],
                 [ 0.6665684644693786, 0.5099050969883188 ],
                 [ 0.6073065334222791, 0.44088534404774926 ]
              ],
        "29": [
                 [ 0.7352784697465312, 0.5251685807002762 ],
                 [ 0.666568469131273, 0.5099051138567011 ],
                 [ 0.6073065396002566, 0.44088536610467854 ]
              ]
    }
}
```
It can also be noted that the simulations do not report every single step unless
requested: in this example, for instance, the frequency of sampling ("snapshot_frequency") was set to 20 during the launch of the program.  
Only the start and the end states are always guaranteed to be saved, the
user can otherwise dictate the granularity they desire.

The simulation is considered to have ended when the system reaches its limit solution (or when successive steps bring no further progress more broadly) or after the number of steps defined by the user.
Periodic systems will always run for the number of steps given to them.

---

## Requirements
Python version supported : 3.12 | 3.13 | 3.14  

The project was tested both on Windows and Linux.  
The full list of requirements for use is in [requirements.txt](https://github.com/Stefano-913/friedkin_johnsen/blob/main/requirements.txt).

## Installation
Since the latest Python version isn't supported, the suggested way to install the `Friedkin-Johnsen` package is making use of [conda](https://anaconda.org/channels/conda-forge/packages/python/overview) environments:  

1. if you don't have a suitable conda environment that maintains any of the supported Python versions already, create one:  
('env_name' being a placeholder for your chosen name)
```bash
  conda create --name <env_name> python=3.14
```
2. once the environement is established, please proceed with the installation as such:
```bash
  conda activate <env_name>
  git clone https://github.com/Stefano-913/friedkin_johnsen.git
  cd friedkin_johnsen
  conda install --file requirements.txt
  python -m pip install .
```

For development, it's recommended to also use the `requirements_dev` file in addition to the regular one and add the `--editable` flag instead:

```bash
  conda install --file requirements.txt
  conda install --file requirements_dev.txt
  python -m pip install --editable .
```

---

## Usage
After installation, the module can be simply called from CLI by its name, _friedkin_johnsen_.

There are many flags that the program can be launched with, that can be largely grouped by scope:
- settings for the number of simulations and workers;
- settings for the simulation(s) in and of themselves;
- file handling, that include the configuration file (explained more in depth [here](#configuration-file)).

```
usage: friedkin-johnsen [-h] [--no-simulations NO_SIMULATIONS] [--no-workers NO_WORKERS]
                        [--max-steps MAX_STEPS] [--tolerance TOLERANCE]
                        [--snapshot-freq SNAPSHOT_FREQ] [--config-file CONFIG_FILE]
                        [--config-dir CONFIG_DIR] [--reset-config] [--output-file OUTPUT_FILE]
                        [--output-dir OUTPUT_DIR]

Simulation of a Friedkin-Johnsen opinion model.

options:
  -h, --help            show this help message and exit
  --no-simulations, -n NO_SIMULATIONS
                        Number of simulations to be executed with the given configuration file
                        (default=1).
  --no-workers, -w NO_WORKERS
                        The number of worker threads to use for parallel computation (default=4).  

  --max-steps, -s MAX_STEPS
                        Maximum number of cycles before the simulation is stopped regardless of
                        convergence (default=10_000).
  --tolerance, -tol TOLERANCE
                        Tolerance used in the comparison of floating-point numbers (default=1e-10).
  --snapshot-freq, -f SNAPSHOT_FREQ
                        Number of iterations between consecutive 'extra' snapshots other than the
                        first (k=0) and the last reached (k=steps, if not interrupted).Default entails
                        no extra snapshots.  

  --config-file, -c CONFIG_FILE
                        Custom name of the configuration file (default='matrix_config.json').
  --config-dir, -cd CONFIG_DIR
                        Directory where the configuration file is located/created. The directory will
                        be created if it didn't exist beforehand (default is current directory).
  --reset-config, -rc   Add this flag to reset the preexisting configuration file to the default values.
  --output-file, -o OUTPUT_FILE
                        Custom name for the simulation(s) output file
                        (default='simulation_result.json').
  --output-dir, -od OUTPUT_DIR
                        Directory where the file containing the output of the simulation(s) will be
                        located/created. The directory will be created if it didn't exist beforehand
                        (default is current directory).
```

While many of the flags can be deemed self-explanatory, there are a few worth diving deeper into, namely:
tolerance, snapshot-freq, config-file.

#### Tolerance:  
"Tolerance" is mainly used for the comparison of floating point values in numerous points of the program.  
The most significant impact would be during the convergence check, where a comparison between the current simulation state and another floating-point vector is executed (said vector being the limit solution or the following step): an higher tolerance would simply make the simulation end sooner as the convergence criterion would be more easily satisfied.  
This aspect again is largely inconsequential for oscillating models.

> [!NOTE]
> "Tolerance" is also used in the comparison between the susceptibility matrix's values and "1" to assess whether or not to use the Friedkin-Johnsen model or switch to De Groot: in case of all susceptibility values exceptionally close to "1" or extremely lask tolerance, one could inadvertedly run a De Groot simulation.

#### Snapshot frequency
This variable was already briefly introduced in an example in the ["matrices"](#the-matrices) section and it simply dictates the frequency at which the user wishes to save intermediate steps of the simulation.  
The first and last step will always be saved in the output file, so this input just dictates the number of snapshots taken throughout the simulation instead.

#### Configuration file
The configuration file is the primary tool that handles which matrices are actually loaded into the model.  
As previously mentioned, every matrix can be either loaded from a file or randomly generated: user provided matrices are always given priority, as rng ones are meant to act as filler for missing pieces and hence prioritize seamless integration.  
**For this reason, entries such as "number_of_nodes" aren't to be seen as descriptive of the actual output model; but rather as backup inputs in case the user didn't provide any matrix to deduce that information from.**

The file is conceptually composed of two sections: a universal one (applied to all matrices) and a matrix-specific one.  
The universal section is constituted of:
- "number of nodes": is the number of agents used in the matrix generation without any user-provided one to act as reference (cited above as **n**);
- "mtx_files_directory" is the directory where the matrix files are located (assuming they are together). Relative paths are also accepted and they are resolved against the "config-dir" input path (current working directory by default).

In the individual section, every matrix has the "file_name" entry, which is in fact the file where the matrix is looked for (accepted file formats are either .csv or .json, more [here](#matrix-format-input)).  
If "file_name" is a relative path, it is resolved against "mtx_files_directory" if present, otherwise against "config-dir".

Every entry in the "params" section is used only and only if that matrix is randomly generated and otherwise disregarded. Among these, the most noteworthy entry is the seed, which can be defined for each individual matrix (the default "null" seed generates a different matrix every simulation).

```python
{
  "mtx_files_directory": null,
  "number_of_nodes": 1000,
  "matrices": {
    "adjacency": {
      "file_name": null,
      "params": {
        "mean_node_degree": 6,
        "prob_rewire_edge": 0.1,
        "weights_variability": 0.5,
        "min_edge_weight": 0.01,
        "tries": 100,
        "seed": null
      }
    },
    "prejudice": {
      "file_name": null,
      "params": {
        "no_of_topics": 1,
        "mean_prejudice": 0.5,
        "std_prejudice": 0.25,
        "seed": null
      }
    },
    "susceptibility": {
      "file_name": null,
      "params": {
        "mean_susceptibility": 0.5,
        "std_susceptibility": 0.25,
        "seed": null
      }
    }
  }
}
```
For further details about the "param" arguments in the matrix-specific sections, the user is recommended to check the documentation of the [rng builders](https://stefano-913.github.io/friedkin_johnsen/API/matrices/build_rng_matrices.html).

> [!WARNING]
> It's highly unadvised to fix the same seed between prejudice and susceptibility matrices, as they share sampling technique and it would result in every node having a prejudice value identical to its susceptibility.

#### Matrix format input

Matrices can be provided in either .csv or .json files:
- **csv**: accepted format is a file containing only a sequence of numbers separated by commas, with rows separated by newlines;  
```csv
0, 1
1, 0
```
- **json**: there are actually two accepted formats:
  * plain list;  
`[[0, 1], [1, 0]]`
  * in a dictionary, under the "matrix" key.  
`{... , "matrix": [[0, 1], [1, 0]], ...}`

>[!NOTE]
>A 1D input matrix (`[0, 1,... 0]`) can also be accepted and is considered to represent **n** agents with one topic, as an alternative notation for a 2D matrix of **n**x**1** shape (`[[0], [1],... [0]]`).  
> This is done to improve readability in single topic simulations (`[0, 1, 0]` VS `[[0], [1], [0]]`) and comes at the expense of consistency only, since a single user wouldn't really have any simulation to begin with anyway.  
>A 2D input of shape **1**×**k** (`[[0, 1, 0]]`) keeps the standard meaning of one agent with **k** topics.

#### Matrix requirements
As discussed in the [models](#the-models) section, the matrices are subject to some requirements.
The most strict ones are the following (an infringement on these will throw an error):
- **adjacency matrix** must be a square 2D matrix with no row comprised entirely of "0"s (every agent must have an incoming edge);
- **susceptibility** must be square 2D diagonal matrix.

The mathematical requirements that the package will be able to enforce (with warning):
- **adjacency matrix** is required to have all non-negative entries (their absolute value will be taken);
- **adjacency matrix** is required to be stochastic (row-normalization will occur);
- **susceptibility matrix** is required to have its values comprised between 0 and 1 (linear rescaling will occur);

Lastly, without even warnings:
- **prejudice matrix** will be linearly rescaled as well to use the [0, 1] interval to the fullest if it wasn't already but, far from an actual requirement, it's an arbitrary choice to guarantee ease of comparison in simulations with possibly different opinion intervals.

Input matrices are expected to share the same number of agents. This requirement translates in pratice to:
- **adjacency** has the same shape as **susceptibility** (**n**x**n**);
- **prejudice** has the same number of rows  as the other ones (**n**x**k**).

Generated matrices will automatically satisfy all of the requirements.

---

## Example use

#### All user-provided matrices
If a user wanted to provide all three matrices for a deterministic simulation, below there are examples of the acceptable matrix formats.  
For the current example, suppose all the matrix files to be in the current directory.
##### file: adjacency.csv
```csv
0, 0, 1, 0
1, 0, 3, 0
1, 2, 0, 2
0, 1, 0, 0
```

##### file: prejudice.json
```json
[[0.5, 0.2, 0.1],
 [1, 0.7, 0],
 [0.5, 0.2, 0.1],
 [0.2, 0.2, 0.2]]
```

##### file: susceptibility.json
```json
{"matrix_name": "susceptibility",
 "matrix": [[0.5, 0, 0, 0],
            [0, 0.3, 0, 0],
            [0, 0, 0.5, 0],
            [0, 0, 0, 1]]}
```
Given these matrix files, the program can be launched:
```bash
$ friedkin-johnsen
The user may now modify the configuration file 'matrix_config.json'
in the current directory according to their preferences.
Press the Enter key when finished to proceed with the simulation(s):
```
Since no "--config-dir"/"-cd" or option was added, the configuration file is created in the current directory.  
It can now be edited with the file paths of the matrices. Since the user-provided matrices take precedence over the machine-generated ones (and here we generate none), all the other parameters can be left untouched or even have their keys deleted.
``` json
{
  "mtx_files_directory": null,
  "number_of_nodes": 1000,
  "matrices": {
    "adjacency": {
      "file_name": "adjacency.csv",
      "params": {...}
    },
    "prejudice": {
      "file_name": "prejudice.json",
      "params": {...}
    },
    "susceptibility": {
      "file_name": "susceptibility.json"
    }
  }
}
```
After pressing the Enter key, a "simulation_result.json" file is created which contains the solution of our simulation.

Configuration files can be reused for multiple simulations, but if the user would like to reset the current one to default values, they can add the '-rc' flag to the package call.
```bash
$ friedkin-johnsen -rc
```

#### Randomly generated matrix
Suppose that we now wanted to study the behavior of the model using a random adjacency matrix:  
all we need to do is add "prejudice.json" and "susceptibility.json" in the configuration file, just like before, leaving the "file_name" entry of "adjacency" empty and instead fixing some parameters of interest in its "param" section:
```json
{
  "mtx_files_directory": null,
  "number_of_nodes": 1000,
  "matrices": {
    "adjacency": {
      "file_name": null,
      "params": {
        "mean_node_degree": 3,
        "prob_rewire_edge": 0.1,
        "weights_variability": 0.5,
        "min_edge_weight": 0.01,
        "tries": 100,
        "seed": null
      }
    },
    "prejudice": {
      "file_name": "prejudice.json",
      "params": {...}
    },
    "susceptibility": {
      "file_name": "susceptibility.json",
      "params": {...}
    }
  }
}
```
Make sure to read the [documentation](https://stefano-913.github.io/friedkin_johnsen/API/matrices/build_rng_matrices.html) of the respective builders as you do that, otherwise it's very easy to insert invalid values: here, for example, setting the "mean_node_degree" any higher would've triggered an Error; as we are trying to create an adjacency matrix with 4 nodes and "mean_node_degree" is required to be lower than the requested number of nodes but higher than 1 (hence, in this case, either 2 or 3).

If the user wants randomly generated matrices that still yield reproductible results across simulations, it's recommended to fix the seed with due caution ([see warning](#configuration-file)).

Notice how the "number of nodes" entry can still be left untouched: we provided two matrices that the program can deduce that from, so the parameter from the file just isn't used. The user is still encouraged to update it to be representative of the actual number of agents in the simulation though, mainly for ease of checking and documenting purposes.    
If we were to generate all three matrices, that entry would then become mandatory.

> [!NOTE]
>**3** is the **minimum number of users required** for the random matrices to be generated, either manually inserted in the config file entry or implicitly defined via input.

#### Matrices in other directories
If your matrices are in a directory different from the one you're currently in, another option is to simply choose to use an absolute path:
``` json
{
  "mtx_files_directory": null,
  "number_of_nodes": 1000,
  "matrices": {
    "adjacency": {
      "file_name": "absolute/path/to/adjacency/file.csv",
      ...
      }}}
```
Relative paths also work, and they can be really handy, but in more complex cases the dependencies can become confusing pretty fast:  a relative path gets first resolved against the "mtx_files_directory" entry and, if that's empty, against the directory the configuration file is in.

In a relatively common case, if you were to save all the matrices in the same directory, that's the best use of "mtx_files_directory", as it groups the shared portion of the paths:  

```json
{
  "mtx_files_directory": "shared/file/.../path",
...
  "matrices": {
    "adjacency": {
      "file_name": "adjacency.csv",
      ...
      }
    },
    "prejudice": {
      "file_name": "prejudice.csv",
      ...
    },
    "susceptibility": {
      "file_name": "susceptibility.csv",
      ...
    }
}
```
If the "mtx_files_directory" were also relative, it would still resolved against the directory the configuration file is in (that defaults to the current directory anyway).

In case of every possible path being relative, one can think of the resolution process as a hierarchy of directories: every relative directory resolves against the one above it (and defaults to it also).  
Current directory > *--config-dir* > "mtx_files_directory" > "file_name"

Again, this is how it works but usually there's just no need to define a config-dir different from the current one.

---

## Directory structure
![directory structure flowchart](friedkin_johnsen/project_flowchart.png)
Here we can see a clearer picture of the import dependencies, which will be of great help in the discussion of the organization of the modules:
- [`error_messages`](https://stefano-913.github.io/friedkin_johnsen/API/error_messages.html): an helper module to improve context in errors (admittedly superfluous and mainly used to familiarize with the libraries);
-  [**`matrix_funcs`**](https://stefano-913.github.io/friedkin_johnsen/API/matrices/matrix_functions.html): package containing all matrix-related functions, with the [`get_matrices.py`](https://stefano-913.github.io/friedkin_johnsen/API/matrices/get_matrices.html) module as primary access point:  
   * [`load_matrices_from_files.py`](https://stefano-913.github.io/friedkin_johnsen/API/matrices/load_matrices_from_files.html) and [`matrix_conversion.py`](https://stefano-913.github.io/friedkin_johnsen/API/matrices/matrix_conversion.html) mainly provide the tools to extract a matrix from .json or .csv file and convert it to np.ndarray type;
   * [`matrix_check.py`](https://stefano-913.github.io/friedkin_johnsen/API/matrices/matrix_check.html) and [`matrix_utils.py`](https://stefano-913.github.io/friedkin_johnsen/API/matrices/matrix_utils.html) work to retrieve information from input matrices and normalize them, respectively;
   * [`get_matrices.py`](https://stefano-913.github.io/friedkin_johnsen/API/matrices/get_matrices.html) completes the process by using the previous modules to retrieve the matrices, convert and validate them and finally adding the missing ones using [`build_rng_matrices.py`](https://stefano-913.github.io/friedkin_johnsen/API/matrices/build_rng_matrices.html);
*  [**`opinion models`**](https://stefano-913.github.io/friedkin_johnsen/API/opinion_models/opinion_models.html): contains the opinion models ([`base opinion model`](https://stefano-913.github.io/friedkin_johnsen/API/opinion_models/base_model.html), [`De Groot`](https://stefano-913.github.io/friedkin_johnsen/API/opinion_models/de_groot.html), [`Friedkin-Johnsen`](https://stefano-913.github.io/friedkin_johnsen/API/opinion_models/friedkin_johnsen.html));
* [`simulation.py`](https://stefano-913.github.io/friedkin_johnsen/API/simulation.html) introduces the chance to run parallel simulations;
* [`handle_config_file.py`](https://stefano-913.github.io/friedkin_johnsen/API/handle_config_file.html) and [`output_file.py`](https://stefano-913.github.io/friedkin_johnsen/API/output_file.html) simply handle the configuration and output files respectively.


## Testing
The tests of the various modules are provided in the corresponding [tests](https://github.com/Stefano-913/friedkin_johnsen/tree/main/friedkin_johnsen/tests) directory and executed from the project root directory with the following command:

```bash
python -m pytest ./friedkin_johnsen/tests/ --cov=friedkin_johnsen --cov-config=.coveragerc
```

The [pytest](https://pytest.org) package was used for the tests.  
The coverage of the project is 95%, with only the `__main__` and the purely virtual methods of `BaseOpinionModel` not being run in the tests.

Running the tests in the [`test_shared_models.py`](https://github.com/Stefano-913/friedkin_johnsen/blob/main/friedkin_johnsen/tests/test_opinion_models/test_models_shared.py) unit creates a tests/plots/ directory for visually checking the opinion models' output.
Due to [documented](https://github.com/actions/setup-python/issues/1102) inconsistencies with Tcl on Windows CI seemingly also present in Python 3.12, the graphic components are disabled by default on Windows.  

Helper functions have been used to simulate input files, especially for the loading of matrices and the creation of configuration files. These have been tested lightly, as their interconnectedness with the functions they were meant to test provided partial mutual validation due to the circularity of writing in a file and reading from it.

---

## Known issues

**Commit history:** during the writing of the project I conflated commit and push standards, so I committed only every few weeks and the history has very few large commits instead of small incremental ones.  
I realized my mistake after the completion of the project and there has been an attempt to improve the workflow in the writing of the documentation, but the earlier history can't be rewritten to reflect the real development steps.  
I am of course available for any clarification or further discussion.

## Bibliography
- Anton V.Proskurnikov, Roberto Tempo, Ming Cao, Noah E. Friedkin;
"Opinion evolution in time-varying social influence networks
with prejudiced agents";

- Anton V.Proskurnikova, Roberto Tempo;
"A Tutorial on Modeling and Analysis of Dynamic Social
Networks. Part I".

## Contributing

Pull requests are welcome. For major changes, please open an issue first
to discuss what you would like to change.

Please make sure to update tests as appropriate.

## License

[MIT](https://choosealicense.com/licenses/mit/)