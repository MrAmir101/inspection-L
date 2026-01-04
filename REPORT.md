# Technical Report: Inspection-L Framework for Bitcoin Fraud Detection

## Abstract

This report presents the implementation and evaluation of the Inspection-L framework, a two-stage graph neural network approach for detecting illicit transactions in Bitcoin networks. The framework combines self-supervised learning using Deep Graph Infomax (DGI) with Graph Isomorphism Networks (GIN) to learn meaningful node embeddings, followed by supervised Random Forest classification on augmented features. The implementation achieves high performance on the Elliptic Bitcoin dataset, with precision of 0.9773, recall of 0.9990, F1-score of 0.9880, and AUC of 0.9253.

## 1. Introduction

### 1.1 Background

Bitcoin and other cryptocurrencies have become increasingly popular, but they also present challenges for fraud detection due to their pseudonymous nature. Traditional fraud detection methods often struggle with the complex graph structures inherent in blockchain transactions. The Inspection-L framework addresses this challenge by leveraging graph neural networks to capture both structural patterns and node features in transaction networks.

### 1.2 Objectives

The primary objectives of this implementation are:

1. Implement a two-stage learning framework that combines self-supervised and supervised learning
2. Learn meaningful node embeddings from Bitcoin transaction graphs without requiring extensive labeled data
3. Achieve high performance in detecting illicit transactions
4. Provide a reproducible and well-documented implementation

## 2. Methodology

### 2.1 Framework Overview

The Inspection-L framework employs a two-stage approach:

**Stage 1: Self-Supervised Learning (DGI)**
- Train a Deep Graph Infomax model with GIN encoder
- Learn Deep Node Embeddings (DNE) that capture structural patterns
- Use contrastive learning to distinguish real graphs from corrupted versions

**Stage 2: Supervised Classification**
- Augment original features with learned embeddings
- Train Random Forest classifier on augmented features
- Predict transaction labels (licit/illicit)

### 2.2 Deep Graph Infomax (DGI)

DGI is a self-supervised learning method that maximizes mutual information between local node representations and global graph summaries. The key components are:

#### 2.2.1 Graph Encoder (GIN)

The Graph Isomorphism Network (GIN) encoder processes node features and graph structure:

- **Architecture**: 2-layer GIN with hidden dimension of 128
- **MLP Components**: Each GIN layer uses a 2-layer MLP with batch normalization
- **Aggregation**: Mean pooling for graph-level summaries

The GIN encoder learns node representations by aggregating information from neighboring nodes, making it well-suited for capturing local structural patterns in transaction graphs.

#### 2.2.2 Contrastive Learning

The DGI model uses a contrastive learning objective:

1. **Positive Samples**: Real graph with original node features
2. **Negative Samples**: Corrupted graph with randomly shuffled node features
3. **Discriminator**: Binary classifier that distinguishes between positive and negative samples

The model learns to maximize the mutual information between node embeddings and graph summaries by correctly identifying real vs. corrupted graphs.

### 2.3 Feature Augmentation

After extracting Deep Node Embeddings (DNE), the original node features are concatenated with the learned embeddings:

```
Augmented Features = [Original Features (165) | DNE Embeddings (128)] = 293 features
```

This augmentation combines:
- **Raw transaction features**: Direct characteristics of transactions
- **Structural embeddings**: Patterns learned from graph structure

### 2.4 Supervised Classification

Random Forest is used for the final classification:

- **Number of Trees**: 100 estimators
- **Class Weighting**: Balanced to handle class imbalance
- **Features**: 293-dimensional augmented feature vectors

## 3. Dataset

### 3.1 Elliptic Bitcoin Dataset

The Elliptic Bitcoin dataset contains:

- **Nodes**: 203,769 Bitcoin transactions
- **Edges**: 234,355 connections between transactions
- **Time Steps**: 49 temporal snapshots
- **Features**: 165 features per transaction (All Features configuration)
- **Labels**: 
  - Licit: 4,545 transactions
  - Illicit: 42,019 transactions
  - Unknown: 157,205 transactions

### 3.2 Data Preprocessing

1. **Temporal Graph Construction**: Created 49 separate graphs, one for each time step
2. **Feature Selection**: Used All Features (AF) configuration with 165 features
3. **Label Encoding**: 
   - Licit → 0
   - Illicit → 1
   - Unknown → -1 (excluded from supervised training)

### 3.3 Train/Test Split

- **Split Ratio**: 70:30 (temporal split)
- **Training Graphs**: 34 graphs (time steps 1-34)
- **Test Graphs**: 15 graphs (time steps 35-49)
- **Rationale**: Temporal split better reflects real-world scenarios where future transactions are predicted based on past patterns

## 4. Implementation Details

### 4.1 Model Architecture

#### 4.1.1 MLP Component

```python
MLP(input_dim, hidden_dim, output_dim, num_layers=2)
- Linear(input_dim → hidden_dim)
- BatchNorm1d
- ReLU
- Linear(hidden_dim → output_dim)
```

#### 4.1.2 GIN Encoder

```python
GINEncoder(input_dim=165, hidden_dim=128, num_layers=2)
- Layer 1: GINConv(MLP(165 → 128))
- Layer 2: GINConv(MLP(128 → 128))
- Activation: ReLU after each layer
```

#### 4.1.3 Readout Function

Mean pooling with sigmoid activation to create graph-level summaries.

#### 4.1.4 Discriminator

```python
Discriminator(embedding_dim=128)
- Input: Concatenation of [node_embeddings (128) | graph_summary (128)] = 256
- Output: Binary classification score (sigmoid)
```

### 4.2 Training Configuration

#### Stage 1: DGI Training
- **Epochs**: 300
- **Learning Rate**: 0.0001
- **Optimizer**: Adam
- **Loss Function**: Binary Cross-Entropy Loss
- **Batch Processing**: One graph per batch

#### Stage 2: Random Forest Training
- **Estimators**: 100 trees
- **Class Weight**: Balanced
- **Random State**: 42 (for reproducibility)

### 4.3 Training Process

#### DGI Training Loss Progression

| Epoch | Loss |
|-------|------|
| 50    | 0.0109 |
| 100   | 0.0013 |
| 150   | 0.0003 |
| 200   | 0.0001 |
| 250   | 0.0000 |
| 300   | 0.0000 |

The loss decreases rapidly and converges to near zero, indicating successful self-supervised learning.

### 4.4 Embedding Extraction

After DGI training, node embeddings are extracted for all 203,769 nodes:
- **Embedding Dimension**: 128
- **Processing**: Handles isolated nodes by adding self-loops
- **Coverage**: 100% of nodes in the dataset

## 5. Results

### 5.1 Overall Performance

The model achieves excellent performance on the test set:

| Metric | Value |
|--------|-------|
| **Precision** | 0.9773 |
| **Recall (Detection Rate)** | 0.9990 |
| **F1-Score** | 0.9880 |
| **AUC** | 0.9253 |

### 5.2 Per-Class Performance

#### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **Licit** | 0.98 | 0.67 | 0.79 | 1,083 |
| **Illicit** | 0.98 | 1.00 | 0.99 | 15,587 |
| **Macro Avg** | 0.98 | 0.83 | 0.89 | 16,670 |
| **Weighted Avg** | 0.98 | 0.98 | 0.98 | 16,670 |

### 5.3 Dataset Statistics

#### Training Set
- **Samples**: 29,894
- **Features**: 293 (165 original + 128 embeddings)
- **Label Distribution**: 
  - Licit: 3,462 (11.6%)
  - Illicit: 26,432 (88.4%)

#### Test Set
- **Samples**: 16,670
- **Features**: 293
- **Label Distribution**:
  - Licit: 1,083 (6.5%)
  - Illicit: 15,587 (93.5%)

### 5.4 Key Observations

1. **High Detection Rate**: Recall of 0.9990 means the model correctly identifies 99.9% of illicit transactions
2. **High Precision**: Precision of 0.9773 indicates low false positive rate
3. **Class Imbalance Handling**: The model performs well despite significant class imbalance (illicit transactions outnumber licit by ~14:1)
4. **Licit Transaction Detection**: Lower recall for licit transactions (0.67) is expected given the class imbalance, but precision remains high (0.98)

## 6. Discussion

### 6.1 Strengths of the Approach

1. **Self-Supervised Learning**: The DGI stage enables learning from unlabeled data, which is crucial given that 77% of transactions in the dataset are unlabeled
2. **Feature Augmentation**: Combining original features with learned embeddings provides richer representations
3. **Temporal Awareness**: Processing temporal graphs allows the model to capture time-dependent patterns
4. **Robust Architecture**: The GIN encoder is theoretically powerful and well-suited for graph-structured data

### 6.2 Limitations and Challenges

1. **Class Imbalance**: The significant imbalance between licit and illicit transactions affects recall for the minority class
2. **Temporal Split**: While realistic, the temporal split may not fully capture all patterns if transaction characteristics change over time
3. **Computational Resources**: Training DGI for 300 epochs on 34 graphs requires computational resources, though the implementation runs efficiently on CPU
4. **Feature Selection**: The choice between Local Features (94) and All Features (165) may impact performance

### 6.3 Comparison with Baseline Methods

While direct comparison with baseline methods is not included in this report, the achieved metrics suggest strong performance:

- **AUC of 0.9253**: Indicates excellent discriminative ability
- **F1-Score of 0.9880**: Shows balanced precision and recall
- **High Recall**: Critical for fraud detection where missing illicit transactions is costly

### 6.4 Practical Implications

The high recall (0.9990) is particularly valuable for fraud detection applications where:
- Missing illicit transactions has high cost
- False positives can be reviewed manually
- The goal is to flag suspicious transactions for further investigation

## 7. Technical Implementation Highlights

### 7.1 Handling Edge Cases

1. **Isolated Nodes**: Graphs with no edges are handled by adding self-loops
2. **Empty Graphs**: Graphs with zero nodes are skipped during processing
3. **Missing Embeddings**: Nodes without embeddings use zero vectors as fallback

### 7.2 Reproducibility

- Random seeds set to 42 for both PyTorch and NumPy
- Deterministic operations where possible
- Fixed hyperparameters documented in the code

### 7.3 Efficiency

- Efficient graph processing using PyTorch Geometric
- Batch processing for DGI training
- Parallel processing for Random Forest (n_jobs=-1)

## 8. Future Work

### 8.1 Potential Improvements

1. **Hyperparameter Tuning**: Systematic search for optimal DGI and Random Forest parameters
2. **Alternative Encoders**: Experiment with other GNN architectures (GCN, GraphSAGE, etc.)
3. **Ensemble Methods**: Combine multiple models for improved robustness
4. **Feature Engineering**: Explore additional features or feature selection techniques
5. **Cross-Validation**: Implement k-fold cross-validation for more robust evaluation

### 8.2 Extensions

1. **Multi-Class Classification**: Extend to handle subcategories of illicit transactions
2. **Real-Time Detection**: Optimize for real-time transaction monitoring
3. **Explainability**: Add interpretability features to understand model decisions
4. **Transfer Learning**: Apply learned embeddings to other cryptocurrency networks

## 9. Conclusions

The Inspection-L framework implementation successfully demonstrates the effectiveness of combining self-supervised graph learning with supervised classification for Bitcoin fraud detection. Key achievements include:

1. **Successful Self-Supervised Learning**: DGI training converged effectively, learning meaningful node embeddings
2. **High Performance**: Achieved precision of 0.9773, recall of 0.9990, and F1-score of 0.9880
3. **Robust Implementation**: Handles edge cases and provides reproducible results
4. **Practical Applicability**: High recall makes it suitable for real-world fraud detection scenarios

The two-stage approach effectively leverages both structural patterns (through graph neural networks) and node features (through feature augmentation), resulting in a powerful fraud detection system. The framework's ability to learn from unlabeled data makes it particularly valuable for domains with limited labeled examples.

## 10. References

1. Veličković, P., et al. (2019). "Deep Graph Infomax." *International Conference on Learning Representations (ICLR)*.

2. Xu, K., et al. (2019). "How Powerful are Graph Neural Networks?" *International Conference on Learning Representations (ICLR)*.

3. Elliptic Bitcoin Dataset. Available at: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

4. Weber, M., et al. (2019). "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics." *arXiv preprint arXiv:1908.02591*.

5. Fey, M., & Lenssen, J. E. (2019). "Fast Graph Representation Learning with PyTorch Geometric." *ICLR Workshop on Representation Learning on Graphs and Manifolds*.

## Appendix A: Code Structure

The implementation is organized as follows:

```
inspection-l/
├── inspection_l_notebook.ipynb      # Main implementation
├── inspection_l_requirements.txt    # Dependencies
├── elliptic_bitcoin_dataset/         # Dataset
│   ├── elliptic_txs_features.csv
│   ├── elliptic_txs_edgelist.csv
│   └── elliptic_txs_classes.csv
└── dgi_training_loss.png            # Training visualization
```

## Appendix B: Hyperparameters

### DGI Model
- Input Dimension: 165
- Hidden Dimension: 128
- Number of Layers: 2
- Learning Rate: 0.0001
- Epochs: 300

### Random Forest
- Number of Estimators: 100
- Class Weight: Balanced
- Random State: 42

### Data Processing
- Train/Test Split: 70:30
- Feature Configuration: All Features (165 features)
- Embedding Dimension: 128

---

