# Multi-View Deep Learning Framework for Cardiovascular Disease Detection

## Overview

This project implements the first stage of a novel, multi-view framework for comprehensive cardiovascular disease detection from 12-lead ECG signals. The framework consists of four parallel feature extraction models that analyze ECG signals from different perspectives:

1. **CNN-Transformer Branch**: Captures spatiotemporal dynamics using hybrid 1D-CNN and Transformer architecture
2. **GNN Branch**: Models spatial inter-lead dependencies using Graph Neural Networks
3. **Physiological Branch**: Embeds clinical domain knowledge using handcrafted features
4. **CWT-CNN Branch**: Analyzes time-frequency characteristics using Continuous Wavelet Transform

## Architecture

### Feature Extraction Branches

#### 1. CNN-Transformer Branch (`CNNTransformer_Branch`)
- **Purpose**: Captures local morphological patterns and long-range temporal dependencies
- **Architecture**: 
  - 1D CNN layers for local feature extraction
  - Transformer Encoder for modeling long-range dependencies
  - Global average pooling for final feature representation
- **Input**: Raw 12-lead ECG signals `[batch_size, 12, signal_length]`
- **Output**: Feature vector `[batch_size, 256]`

#### 2. GNN Branch (`GNN_Branch`)
- **Purpose**: Discovers and models correlations between ECG leads
- **Architecture**:
  - Learnable adjacency matrix for lead correlations
  - Node feature extraction for each lead
  - Graph Convolutional Network layers
  - Global mean pooling across nodes
- **Input**: Raw 12-lead ECG signals `[batch_size, 12, signal_length]`
- **Output**: Feature vector `[batch_size, 256]`

#### 3. Physiological Branch (`Physiological_Branch`)
- **Purpose**: Embeds clinically relevant handcrafted features
- **Architecture**:
  - Multi-Layer Perceptron (MLP)
  - Batch normalization and dropout for regularization
- **Input**: Physiological features `[batch_size, 32]`
- **Output**: Feature vector `[batch_size, 256]`

#### 4. CWT-CNN Branch (`CWT_CNN_Branch`)
- **Purpose**: Processes time-frequency representations of ECG signals
- **Architecture**:
  - 2D CNN layers for processing scalograms
  - Adaptive average pooling
  - Final projection layers
- **Input**: CWT scalograms `[batch_size, 12, 64, 64]`
- **Output**: Feature vector `[batch_size, 256]`

### Complete Model (`MultiViewECGModel`)
- Combines all four feature extraction branches
- Feature fusion layer for integrating multi-view representations
- Classification head for final prediction
- **Total Parameters**: ~34.8M parameters

## File Structure

```
ecg-zip/
├── utils.py              # Utility functions for feature extraction
├── models.py             # PyTorch model definitions
├── test_models.py        # Test script for model verification
├── requirements.txt      # Updated with required dependencies
└── README_MultiView_ECG.md  # This documentation
```

## Dependencies

The following additional libraries are required:

```
torch>=2.0.0
torch-geometric>=2.0.0
neurokit2>=0.2.0
pywavelets>=1.4.0
numpy
pandas
scipy
```

## Installation

1. Install the required dependencies:
```bash
pip install neurokit2 torch-geometric scipy
```

2. Verify installation by running the test script:
```bash
python test_models.py
```

## Usage

### Basic Model Usage

```python
import torch
from utils import extract_physiological_features, perform_cwt
from models import MultiViewECGModel

# Create model
model = MultiViewECGModel(
    signal_length=5000,
    num_leads=12,
    num_classes=10,
    feature_dim=256
)

# Prepare input data
ecg_signals = torch.randn(batch_size, 12, 5000)  # Raw ECG signals

# Extract features
physiological_features = extract_physiological_features(ecg_signals)
cwt_scalograms = perform_cwt(ecg_signals)

# Forward pass
logits = model(ecg_signals, physiological_features, cwt_scalograms)

# Extract individual branch features
features = model.extract_features(ecg_signals, physiological_features, cwt_scalograms)
```

### Individual Branch Usage

```python
from models import CNNTransformer_Branch, GNN_Branch, Physiological_Branch, CWT_CNN_Branch

# CNN-Transformer Branch
cnn_transformer = CNNTransformer_Branch(input_dim=5000, num_leads=12, output_dim=256)
cnn_features = cnn_transformer(ecg_signals)

# GNN Branch
gnn = GNN_Branch(input_dim=5000, num_leads=12, output_dim=256)
gnn_features = gnn(ecg_signals)

# Physiological Branch
physiological = Physiological_Branch(input_dim=32, output_dim=256)
phys_features = physiological(physiological_features)

# CWT-CNN Branch
cwt_cnn = CWT_CNN_Branch(num_channels=12, output_dim=256)
cwt_features = cwt_cnn(cwt_scalograms)
```

## Utility Functions

### `extract_physiological_features(ecg_batch, sampling_rate=500)`
Extracts comprehensive physiological features from ECG signals including:
- Heart Rate Variability (HRV) features (time and frequency domain)
- ECG delineation features (QRS duration, PR interval, QT interval)
- Basic signal statistics
- Heart rate features
- Morphological features

**Input**: `[batch_size, 12, signal_length]`
**Output**: `[batch_size, 32]`

### `perform_cwt(ecg_batch, wavelet='morl', output_size=(64, 64))`
Performs Continuous Wavelet Transform on ECG signals to generate time-frequency representations.

**Input**: `[batch_size, 12, signal_length]`
**Output**: `[batch_size, 12, 64, 64]`

### `normalize_ecg_batch(ecg_batch)`
Normalizes ECG batch to zero mean and unit variance per lead.

**Input/Output**: `[batch_size, 12, signal_length]`

## Model Parameters

| Branch | Parameters | Description |
|--------|------------|-------------|
| CNN-Transformer | 21,979,200 | Largest branch with CNN and Transformer components |
| GNN | 149,968 | Lightweight graph neural network |
| Physiological | 104,192 | Simple MLP for handcrafted features |
| CWT-CNN | 11,928,000 | 2D CNN for time-frequency analysis |
| **Total** | **34,820,058** | Complete multi-view model |

## Testing

Run the test script to verify all components:

```bash
python test_models.py
```

The test script verifies:
- Utility function correctness
- Individual branch functionality
- Complete model integration
- Parameter counts
- Input/output shape consistency

## Future Extensions

This implementation represents the first stage of the multi-view framework. Future stages will include:

1. **Attention-Based Fusion Layer**: Cross-attention mechanism for intelligent feature integration
2. **Uncertainty-Aware Classification**: Evidential Deep Learning head with confidence scoring
3. **Self-Supervised Pre-training**: Contrastive learning on unlabeled ECG data
4. **Interpretability Module**: Feature attribution and visualization tools

## Notes

- The physiological feature extraction may produce warnings for noisy or irregular signals (expected behavior)
- Model is designed for 12-lead ECG signals with 5000 samples at 500 Hz sampling rate
- All branches output 256-dimensional feature vectors for consistent fusion
- The framework is modular and allows for individual branch usage or complete model integration

## Citation

This implementation is part of a research project on multi-view deep learning for cardiovascular disease detection. Please cite appropriately when using this code.
