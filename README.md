# Inspection-L Framework for Bitcoin Fraud Detection

A two-stage graph neural network framework for detecting illicit transactions in Bitcoin networks using self-supervised learning and supervised classification.

## Overview

The Inspection-L framework combines Deep Graph Infomax (DGI) with Graph Isomorphism Networks (GIN) to learn meaningful node embeddings from Bitcoin transaction graphs, followed by Random Forest classification for fraud detection. This approach leverages both structural patterns and node features to identify illicit transactions.

## Features

- **Two-Stage Learning Approach**:
  - **Stage 1**: Self-supervised DGI training with GIN encoder to learn Deep Node Embeddings (DNE)
  - **Stage 2**: Supervised Random Forest classification on augmented features

- **Temporal Graph Processing**: Handles time-stamped Bitcoin transaction networks
- **Feature Augmentation**: Combines original transaction features with learned embeddings
- **High Performance**: Achieves high precision, recall, and F1-scores on the Elliptic dataset

## Requirements

- Python 3.8+
- PyTorch 2.0.0+
- PyTorch Geometric 2.3.0+
- scikit-learn 1.3.0+
- NumPy 1.24.0+
- Pandas 2.0.0+
- Matplotlib 3.7.0+
- tqdm 4.65.0+

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd inspection-l
```

2. Install required packages:
```bash
pip install -r inspection_l_requirements.txt
```

## Dataset

This project uses the **Elliptic Bitcoin Dataset**, which contains:
- **203,769 nodes** (Bitcoin transactions)
- **234,355 edges** (connections between transactions)
- **49 time steps** (temporal snapshots)
- **3 classes**: licit, illicit, and unknown

The dataset should be placed in the `elliptic_bitcoin_dataset/` directory with the following files:
- `elliptic_txs_features.csv`: Node features
- `elliptic_txs_edgelist.csv`: Edge connections
- `elliptic_txs_classes.csv`: Class labels

## Usage

### Jupyter Notebook

The main implementation is provided as a Jupyter notebook:

```bash
jupyter notebook inspection_l_notebook.ipynb
```

The notebook is organized into the following steps:
1. Environment setup and imports
2. Data loading
3. Temporal graph creation
4. Train/test split
5. Model component definitions
6. Stage 1: DGI training (self-supervised)
7. Training loss visualization
8. Node embedding extraction
9. Feature augmentation
10. Stage 2: Random Forest classification
11. Evaluation

### Configuration

Key parameters can be adjusted in the notebook:

- `USE_ALL_FEATURES`: Set to `True` for All Features (AF, 165 features) or `False` for Local Features (LF, 94 features)
- `DGI_HIDDEN_DIM`: Hidden dimension for the GIN encoder (default: 128)
- `DGI_EPOCHS`: Number of training epochs for DGI (default: 300)
- `DGI_LR`: Learning rate for DGI training (default: 0.0001)
- `RF_ESTIMATORS`: Number of trees in Random Forest (default: 100)
- `TRAIN_RATIO`: Train/test split ratio (default: 0.7)

## Project Structure

```
inspection-l/
├── inspection_l_notebook.ipynb      # Main implementation notebook
├── inspection_l_requirements.txt    # Python dependencies
├── elliptic_bitcoin_dataset/         # Dataset directory
│   ├── elliptic_txs_features.csv
│   ├── elliptic_txs_edgelist.csv
│   └── elliptic_txs_classes.csv
├── README.md                         # This file
└── dgi_training_loss.png            # Training loss visualization
```

## Methodology

### Stage 1: Self-Supervised Learning (DGI)

1. **Graph Encoder**: GIN (Graph Isomorphism Network) processes node features and graph structure
2. **Contrastive Learning**: Model learns to distinguish between real graphs and corrupted versions
3. **Embedding Extraction**: Deep Node Embeddings (DNE) capture structural and feature-based patterns

### Stage 2: Supervised Classification

1. **Feature Augmentation**: Concatenate original features with DNE embeddings
2. **Random Forest Training**: Train classifier on augmented features
3. **Evaluation**: Assess performance using precision, recall, F1-score, and AUC metrics

## Model Architecture

### DGI Components

- **MLP**: Multi-layer perceptron with batch normalization
- **GINEncoder**: Graph Isomorphism Network with configurable layers
- **Readout**: Mean pooling function for graph-level summaries
- **Discriminator**: Binary classifier for contrastive learning

### Training Process

1. For each temporal graph:
   - Generate positive samples (real graph)
   - Generate negative samples (corrupted graph with shuffled features)
   - Train discriminator to distinguish between them
2. Extract node embeddings from trained encoder
3. Augment features and train Random Forest classifier

## Results

The framework achieves high performance on the Elliptic Bitcoin dataset:

- **Precision**: ~0.98
- **Recall (Detection Rate)**: ~0.99
- **F1-Score**: ~0.99
- **AUC**: ~0.93

These results demonstrate the effectiveness of combining self-supervised graph learning with supervised classification for fraud detection.

## Key Features of the Implementation

- **Temporal Graph Handling**: Processes time-stamped transaction networks
- **Robust to Isolated Nodes**: Handles graphs with no edges using self-loops
- **Class Imbalance Handling**: Uses balanced class weights in Random Forest
- **Reproducibility**: Fixed random seeds for consistent results
- **GPU Support**: Automatically detects and uses CUDA if available

## References

- Elliptic Bitcoin Dataset: [https://www.kaggle.com/datasets/ellipticco/elliptic-data-set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
- Deep Graph Infomax (DGI): Veličković et al., "Deep Graph Infomax", ICLR 2019
- Graph Isomorphism Networks (GIN): Xu et al., "How Powerful are Graph Neural Networks?", ICLR 2019

## License

This project is provided for research and educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Contact

For questions or issues, please open an issue on the repository.

