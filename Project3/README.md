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

Use the command `pip install numpy matplotlib sklearn jax seaborn` or replace `pip` with the preferred package manager.

### AstroNN

To access the Galaxy10 dataset used in this project, we refer to the "Getting Started" page for the documentation for AstroNN
[AstroNN](https://astronn.readthedocs.io/en/latest/quick_start.html). The general setup goes as follows (if the explanation here is insufficient, please refer to the link):

Inside of `Project3` directory, run the command: `git clone --depth=1 https://github.com/henrysky/astroNN.git`.

Move to the directory of the new repository: `cd astroNN`.

Run the command: `python -m pip install .`.

Then return to the directory of the Project3 with `cd ..`.

## Sources and documentation

The following libraries were used in this project:

- [NumPy](https://numpy.org/doc/stable/) – numerical computations and array operations.
- [Matplotlib](https://matplotlib.org/stable/) – visualisation and plotting.
- [Scikit-learn](https://scikit-learn.org/stable/) – regression methods, cross-validation, and model evaluation.
- [JAX](https://docs.jax.dev/) – automatic differentiation and numerical optimization.
- [Seaborn](https://seaborn.pydata.org/) - statistical data visualization based on matplotlib.

Other sources:

- LeCun, Yann and Cortes, Corinna and Burges, CJ. (2010). MNIST handwritten digit database. Available at: http://yann.lecun.com/exdb/mnist. 

## Running the code

The code (not including the Jupyter Notebooks) has to be run from the directory Project3/code, so from the root directory run the command `cd Project2/code`.

### Feed-Forward Neural Network
The entirety of the code for the Feed-Forward Neural Network is found in the Jupyter Notebook `Main_FFNN.ipynb`. To reproduce the results, simply run the code in the order of the cells.

### Convolutional Neural Network
The entirety of the code for the Convolutional Neural Network is found in the Jupyter Notebook `CNN.ipynb`. To reproduce the results, simply run the code in the order of the cells.

### Random Forest
