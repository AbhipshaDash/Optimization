# Optimization Behavior of Gradient Methods on a Trojan Detection Dataset

This repository contains my final project for **ELEG601: Optimization for Signal Processing, Machine Learning and Data Science**.

The project studies a binary classification problem from cybersecurity and uses it as a testbed to compare the optimization behavior of different first-order gradient methods. The implementation is written in **Julia** using a **Pluto.jl notebook**.

## Project Overview

The project uses a Trojan-detection network traffic dataset to train a binary classifier that separates normal traffic from Trojan traffic.

The main goal is not only to build a classifier, but also to compare how different optimization algorithms behave on the same machine learning objective.

The model used is **L2-regularized logistic regression**.

The following optimization methods are implemented and compared:

- Vanilla gradient descent
- Stochastic gradient descent
- Accelerated gradient descent / momentum-based method
- Adam optimizer

The comparison focuses on:

- Training loss behavior
- Convergence speed
- Stability
- Step-size sensitivity
- Final classification accuracy

## Repository Contents

| File | Description |
|---|---|
| `final_project.jl` | Pluto.jl notebook containing the Julia implementation |
| `final_project.pdf` | Exported project report |
| `Trojan_Detection.csv` | Dataset used for the experiments |
| `README.md` | Project documentation |

## Dataset

The dataset contains labeled network traffic records for Trojan detection. Each row represents a network flow with numerical traffic features such as packet counts, byte counts, protocol information, and flow duration.

The target label has two classes:

- `Benign` — normal network traffic
- `Trojan` — malicious Trojan-related traffic

Only numeric features are used for training. The features are standardized before running the optimization algorithms.

## Methodology

The workflow of the project is:

1. Load the Trojan detection dataset.
2. Remove missing values.
3. Convert class labels into binary values:
   - Trojan = 1
   - Benign = 0
4. Select numeric feature columns.
5. Standardize the feature matrix.
6. Split the data into training and test sets.
7. Train an L2-regularized logistic regression model.
8. Compare multiple optimization algorithms using loss curves and accuracy.

## Optimization Objective

The project minimizes the L2-regularized logistic regression objective:

```text
f(w) = (1/n) Σ[-y_i log(p_i) - (1-y_i) log(1-p_i)] + (λ/2)||w||²
```

where:

```text
p_i = σ(wᵀx_i)
```

Here, `σ` is the logistic sigmoid function, `w` is the weight vector, `x_i` is the input feature vector, and `y_i` is the binary class label.

This objective is convex, smooth, and strongly convex when λ > 0, making it suitable for studying gradient-based optimization methods.

## Requirements

The project is implemented in Julia.

Main Julia packages used:

- CSV
- DataFrames
- Statistics
- LinearAlgebra
- Random
- Plots
- Pluto

## How to Run

First, install Julia if it is not already installed.

Then open Julia and install Pluto:

```julia
import Pkg
Pkg.add("Pluto")
```

Start Pluto:

```julia
using Pluto
Pluto.run()
```

Open the notebook:

```text
final_project.jl
```

Make sure the dataset file is in the same directory as the notebook:

```text
Trojan_Detection.csv
```

The notebook reads the dataset using:

```julia
CSV.read("Trojan_Detection.csv", DataFrame)
```

## Results Summary

All implemented methods achieved similar final classification performance, with test accuracy around 98%. The main focus of the project was the optimization behavior rather than only maximizing accuracy.

Key observations:

- Adam reduced the objective faster than fixed-step vanilla gradient descent for the chosen hyperparameters.
- Stochastic gradient descent showed noisier behavior because it uses sample-based gradient updates.
- Accelerated gradient descent / momentum produced a smoother optimization trajectory.
- Step size had a clear impact on convergence speed and stability.

Overall, the project connects optimization theory from ELEG601 with a practical supervised learning problem in cybersecurity.

## Course Information

**Course:** ELEG601 — Optimization for Signal Processing, Machine Learning and Data Science  
**Project:** Final Project  
**Language:** Julia  
**Notebook Environment:** Pluto.jl  

## Note

This repository is intended for academic portfolio and project documentation purposes. It includes the project code, dataset, and final report used to compare optimization methods on a Trojan-detection classification task.
