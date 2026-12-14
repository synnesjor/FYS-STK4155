# FYS-STK4155 - Project 3

### By Marie Océane Pilskog, Synne Sigstad Jørgensen and Muhammad Mohsin Mumtaz

Welcome to our repository for Project 3 for FYS-STK3155 / FYS-STK4155!

Here, we present an examination of three different machine learning models in classification of the Galaxy10 DECaLS dataset. We analyse and tune a Feed-Forward Neural Network, a Convolutional Neural Network and build a Random Forest. The results of the analysis include a confusion matrix and ROC curves for each model.

## File Tree and Structure:

```text
├───code
│   └───source
├───data
├───important_results
└───old_scripts

```
- `code` contains all code for analysis and plotting.
- `code/source/` contains source files with useful functions.
- `data/` contains data files that are read and (maybe?) used by the code.
- `important_results` contains figures from the different parts of the project that we deemed important and that are used in a connected report.

## Requirements

### Python Librarires

Use the command `pip install numpy matplotlib sklearn jax seaborn multiprocessing` or replace `pip` with the preferred package manager.

### AstroNN

To access the Galaxy10 dataset used in this project, we refer to the "Getting Started" page for the documentation for
[AstroNN](https://astronn.readthedocs.io/en/latest/quick_start.html). The general setup goes as follows (if the explanation here is insufficient, please refer to the link):

Inside of `Project3` directory, run the command: `git clone --depth=1 https://github.com/henrysky/astroNN.git`.

Move to the directory of the new repository: `cd astroNN`.

Run the command: `python -m pip install .`.

Then return to the directory of the Project3 with `cd ..`.

For the main_random_forest.py file, the data is imported slightly differently. Here you must download this file: https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5, and place it in the data folder in this repository.

## Sources and documentation

The following libraries were used in this project:

- [NumPy](https://numpy.org/doc/stable/) – numerical computations and array operations.
- [Matplotlib](https://matplotlib.org/stable/) – visualisation and plotting.
- [Scikit-learn](https://scikit-learn.org/stable/) – regression methods, cross-validation, and model evaluation.
- [JAX](https://docs.jax.dev/) – automatic differentiation and numerical optimization.
- [Seaborn](https://seaborn.pydata.org/) - statistical data visualization based on matplotlib.
- [AstroNN](https://astronn.readthedocs.io/en/latest/index.html) - to load the Galaxy10 DECaLS dataset.
- [multiprocessing](https://docs.python.org/3/library/multiprocessing.html) - parallelisation of the code.

Other sources:

- Leung, H. W., & Bovy, J. (2019). Deep learning of multi-element abundances from high-resolution spectroscopic data. *Monthly Notices of the Royal Astronomical Society, 483*(3), 3255–3277. https://doi.org/10.1093/mnras/sty3217

## Running the code

The code (not including the Jupyter Notebooks) has to be run from the directory Project3/code, so from the root directory run the command `cd Project2/code`.

### Feed-Forward Neural Network
The entirety of the code for the Feed-Forward Neural Network is found in the Jupyter Notebook `Main_FFNN.ipynb`. To reproduce the results, simply run the code in the order of the cells.

### Convolutional Neural Network
The entirety of the code for the Convolutional Neural Network is found in the Jupyter Notebook `CNN.ipynb`. To reproduce the results, simply run the code in the order of the cells.

### Random Forest
#### Sci-kit
The code for the Random Forest model is split into two: To run the scikit version of the Random Forest, check out the Jupyter Notebook `scikit_random_forest.ipynb`.

#### Self-made Random Forest
To use the code for our own Random Forest model, move directories to the `code` by running the command `cd code` (If you are in the `Project3` directory, if you are in the root directory run `cd Project3/code`). The code in contained in the file `main_random_forest.py`. A few disclaimers: 

- The code may be run in parallel using "pool" in the multiprocessing library (see references for more details). This is an option given in the code: simply set cross_validation_parallel to False if you do not want to run in parallel. If cross_validation_standard is set to True, the code is run without parallelizing the cross-validation. If both are False, neither of the cross-validation algorithms will run.
- When running the cross-validation in parallel, you can decide how many cores the code can utilise by changing the variable `cores_values` in line 15. 
- A fair warning; the code can take up to 30 hours to run with the tuning, if you use the suggested intervals.

Run the code by using the command `python main_random_forest.py`.
