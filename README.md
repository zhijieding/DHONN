# Anonymous Code for DHONN

This repository provides the anonymous implementation of DHONN for node classification on homophilic and heterophilic graph benchmark datasets.

## Overview

DHONN is designed for graph representation learning under both homophilic and heterophilic settings. The implementation includes model definition, dataset loading, training scripts, and evaluation utilities used in the submitted manuscript.

## Dependencies

The experimental environment is based on the following packages:

```txt
python==3.8.12
torch==1.11.0
torch_geometric==2.0.4
torch_sparse==0.6.13
torch_scatter==2.0.9
torch_cluster==1.6.0
torch_spline_conv==1.2.1
numpy
scipy
scikit-learn
```

## Datasets

The experiments are conducted on public graph benchmark datasets, including both homophilic and heterophilic datasets. The dataset loading and preprocessing scripts are included in the repository.

If processed dataset files are not included, they can be regenerated automatically by running the corresponding training script.

## Run

A typical training command is:

```bash
python run_local.py
```

For experiments on a specific dataset, please modify the dataset name and model configuration in the corresponding script or configuration file.

## Repository Structure

```txt
.
├── datasets/        # Dataset loading and preprocessing
├── models/          # Model definitions
├── utils/           # Utility functions
├── run_local.py     # Main running script
└── README.md
```

## Notes for Anonymous Review

This repository is anonymized for double-blind review. Author names, affiliations, personal paths, and non-essential project metadata have been removed.
