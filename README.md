# Groundeep

Groundeep is a research-oriented framework for training and analyzing Deep Belief Networks (DBN) in the context of numerical cognition. This project integrates training pipelines with custom graphical user interfaces to facilitate experimental workflows.

This project is a custom extension of the original framework developed by [Francesco Maria Calistroni]:
- DBN training (https://github.com/francesco-cal98/dbn-training)
- Numerical Analysis Pipeline (https://github.com/francesco-cal98/numerical_analysis_pipeline)

The core purpose and the two primary pipelines remain faithful to the original framework; however, they have been enhanced with dedicated Graphical User Interfaces (GUIs). These interfaces provide a more intuitive workflow and include several bug fixes and robustness improvements for a seamless user experience.

## Key Features
- **GUI-based Management**: Intuitive interfaces for both training (`gui_training.py`) and analysis (`gui_analysis.py`).
- **Pipeline Integration**: Streamlined training scripts for iDBN architectures.
- **Numerical Cognition Tools**: Integrated analysis module for probing model representations (PCA, linear probes, etc.).

## Prerequisites
- Python 3.14
- Required libraries: `pip install -r requirements.txt`

## Usage Guide

### Getting Started
To interact with the framework, simply launch the desired GUI directly from the root `Groundeep/` directory:

- **For Training**:
  ```bash
  python gui_training.py

- **For Analysis**:
  ```bash
  python gui_analysis.py

### Results
All outputs generated during training or analysis, including logs, model weights, and plots, are automatically saved and organized within the `Groundeep/results/` directory.

## License
This project is licensed under the MIT License. 
Copyright (c) 2026 Francesco Montaperto.

## Citation
If you use this work, please cite it as:
Montaperto, F. (2026). Groundeep: Numerical Cognition Analysis Framework. GitHub Repository.