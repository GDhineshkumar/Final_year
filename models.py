"""
Multi-View Deep Learning Models for Comprehensive Cardiovascular Disease Detection.

This module implements four parallel feature extraction branches for analyzing
12-lead ECG signals from different perspectives:
1. CNN-Transformer Branch: Spatiotemporal dynamics
2. GNN Branch: Spatial inter-lead dependencies  
3. Physiological Branch: Clinical domain knowledge
4. CWT-CNN Branch: Time-frequency characteristics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, Batch
import numpy as np
from typing import Tuple, Optional
from utils import get_feature_dimensions


class CNNTransformer_Branch(nn.Module):
    """
    CNN-Transformer Branch for capturing spatiotemporal dynamics.
    
    This branch combines 1D CNN layers for local feature extraction with
    Transformer Encoder layers for modeling long-range temporal dependencies.
    """
    
    def __init__(self, 
                 input_dim: int = 5000,
                 num_leads: int = 12,
                 cnn_channels: list = [64, 128, 256, 512],
                 transformer_dim: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 dropout: float = 0.1,
                 output_dim: int = 256):
        """
        Initialize CNN-Transformer branch.
        
        Args:
            input_dim (int): Input signal length
            num_leads (int): Number of ECG leads
            cnn_channels (list): List of channel sizes for CNN layers
            transformer_dim (int): Hidden dimension for Transformer
            num_heads (int): Number of attention heads
            num_layers (int): Number of Transformer layers
            dropout (float): Dropout rate
            output_dim (int): Output feature dimension
        """
        super(CNNTransformer_Branch, self).__init__()
        
        self.input_dim = input_dim
        self.num_leads = num_leads
        self.transformer_dim = transformer_dim
        self.output_dim = output_dim
        
        # 1D CNN Backbone for local feature extraction
        self.cnn_layers = nn.ModuleList()
        in_channels = num_leads
        
        for i, out_channels in enumerate(cnn_channels):
            self.cnn_layers.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=15, stride=2, padding=7),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
                nn.Dropout(dropout)
            ))
            in_channels = out_channels
        
        # Calculate the sequence length after CNN processing
        # Test with a dummy tensor to get exact dimensions
        with torch.no_grad():
            dummy_input = torch.randn(1, num_leads, input_dim)
            for cnn_layer in self.cnn_layers:
                dummy_input = cnn_layer(dummy_input)
            # dummy_input shape: [1, cnn_channels[-1], seq_length]
            seq_length = dummy_input.shape[2]
        
        self.seq_length = seq_length
        
        # Projection layer to transformer dimension
        self.projection = nn.Linear(cnn_channels[-1], transformer_dim)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_length, transformer_dim))
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=transformer_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Global average pooling and final projection
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.final_projection = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(transformer_dim // 2, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CNN-Transformer branch.
        
        Args:
            x (torch.Tensor): Input ECG tensor with shape [batch_size, 12, signal_length]
            
        Returns:
            torch.Tensor: Feature vector with shape [batch_size, output_dim]
        """
        batch_size = x.shape[0]
        
        # CNN Backbone: Extract local features
        for cnn_layer in self.cnn_layers:
            x = cnn_layer(x)
        
        # x shape: [batch_size, cnn_channels[-1], seq_length]
        
        # Transpose for transformer: [batch_size, seq_length, cnn_channels[-1]]
        x = x.transpose(1, 2)
        
        # Project to transformer dimension
        x = self.projection(x)  # [batch_size, seq_length, transformer_dim]
        
        # Add positional encoding
        x = x + self.pos_encoding
        
        # Transformer Encoder: Model long-range dependencies
        x = self.transformer(x)  # [batch_size, seq_length, transformer_dim]
        
        # Transpose back for global pooling: [batch_size, transformer_dim, seq_length]
        x = x.transpose(1, 2)
        
        # Global average pooling
        x = self.global_pool(x)  # [batch_size, transformer_dim, 1]
        x = x.squeeze(-1)        # [batch_size, transformer_dim]
        
        # Final projection
        x = self.final_projection(x)  # [batch_size, output_dim]
        
        return x


class GNN_Branch(nn.Module):
    """
    GNN Branch for modeling spatial inter-lead dependencies.
    
    This branch uses Graph Neural Networks with a learnable adjacency matrix
    to automatically discover and model correlations between the 12 ECG leads.
    """
    
    def __init__(self,
                 input_dim: int = 5000,
                 num_leads: int = 12,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 output_dim: int = 256):
        """
        Initialize GNN branch.
        
        Args:
            input_dim (int): Input signal length per lead
            num_leads (int): Number of ECG leads (nodes in graph)
            hidden_dim (int): Hidden dimension for GNN layers
            num_layers (int): Number of GNN layers
            dropout (float): Dropout rate
            output_dim (int): Output feature dimension
        """
        super(GNN_Branch, self).__init__()
        
        self.num_leads = num_leads
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Learnable adjacency matrix for lead correlations
        self.adj_matrix = nn.Parameter(torch.randn(num_leads, num_leads))
        # Initialize with small values and make it symmetric
        nn.init.xavier_uniform_(self.adj_matrix)
        self.adj_matrix.data = (self.adj_matrix.data + self.adj_matrix.data.T) / 2
        
        # Node feature extraction (per lead)
        self.node_encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        
        # Calculate the output dimension of node encoder
        # Assuming input_dim = 5000, with multiple stride=2 operations:
        temp_tensor = torch.randn(1, 1, input_dim)
        node_features_dim = self.node_encoder(temp_tensor).shape[1]
        
        # Project to hidden dimension
        self.node_projection = nn.Linear(node_features_dim, hidden_dim)
        
        # GNN layers
        self.gnn_layers = nn.ModuleList()
        for i in range(num_layers):
            self.gnn_layers.append(GCNConv(hidden_dim, hidden_dim))
        
        # Final projection
        self.final_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GNN branch.
        
        Args:
            x (torch.Tensor): Input ECG tensor with shape [batch_size, 12, signal_length]
            
        Returns:
            torch.Tensor: Feature vector with shape [batch_size, output_dim]
        """
        batch_size = x.shape[0]
        
        # Extract node features for each lead
        node_features_list = []
        for lead_idx in range(self.num_leads):
            # Extract features for each lead: [batch_size, 1, signal_length]
            lead_signal = x[:, lead_idx:lead_idx+1, :]
            # Encode features: [batch_size, node_features_dim]
            lead_features = self.node_encoder(lead_signal)
            node_features_list.append(lead_features)
        
        # Stack node features: [batch_size, num_leads, node_features_dim]
        node_features = torch.stack(node_features_list, dim=1)
        
        # Project to hidden dimension: [batch_size, num_leads, hidden_dim]
        node_features = self.node_projection(node_features)
        
        # Apply softmax to make adjacency matrix a valid probability distribution
        adj_matrix_normalized = F.softmax(self.adj_matrix, dim=1)
        
        # Process each sample in the batch
        batch_features = []
        for batch_idx in range(batch_size):
            # Current sample's node features: [num_leads, hidden_dim]
            sample_node_features = node_features[batch_idx]
            
            # Create edge indices from adjacency matrix
            edge_indices = torch.nonzero(adj_matrix_normalized > 0.01, as_tuple=False).T
            if edge_indices.shape[1] == 0:
                # If no edges, create a fully connected graph
                edge_indices = torch.combinations(torch.arange(self.num_leads), 2).T
                edge_indices = torch.cat([edge_indices, edge_indices.flip(0)], dim=1)
            
            # Create edge weights
            edge_weights = adj_matrix_normalized[edge_indices[0], edge_indices[1]]
            
            # Create PyTorch Geometric Data object
            data = Data(
                x=sample_node_features,
                edge_index=edge_indices,
                edge_attr=edge_weights
            )
            
            # Apply GNN layers
            current_features = data.x
            for gnn_layer in self.gnn_layers:
                current_features = gnn_layer(current_features, data.edge_index, edge_weights)
                current_features = F.relu(current_features)
                current_features = self.dropout(current_features)
            
            # Global pooling (mean across all nodes)
            graph_features = global_mean_pool(current_features, batch=torch.zeros(self.num_leads, dtype=torch.long))
            
            batch_features.append(graph_features.squeeze(0))
        
        # Stack batch features: [batch_size, hidden_dim]
        batch_features = torch.stack(batch_features, dim=0)
        
        # Final projection
        output = self.final_projection(batch_features)  # [batch_size, output_dim]
        
        return output


class Physiological_Branch(nn.Module):
    """
    Physiological Branch for embedding clinical domain knowledge.
    
    This branch processes handcrafted physiological features extracted from ECG
    signals using traditional signal processing methods and clinical knowledge.
    """
    
    def __init__(self,
                 input_dim: int = 32,
                 hidden_dims: list = [128, 256, 128],
                 dropout: float = 0.1,
                 output_dim: int = 256):
        """
        Initialize Physiological branch.
        
        Args:
            input_dim (int): Input feature dimension (number of physiological features)
            hidden_dims (list): List of hidden layer dimensions
            dropout (float): Dropout rate
            output_dim (int): Output feature dimension
        """
        super(Physiological_Branch, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Final projection layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Physiological branch.
        
        Args:
            x (torch.Tensor): Input physiological features with shape [batch_size, input_dim]
            
        Returns:
            torch.Tensor: Feature vector with shape [batch_size, output_dim]
        """
        return self.mlp(x)


class CWT_CNN_Branch(nn.Module):
    """
    CWT-CNN Branch for analyzing time-frequency characteristics.
    
    This branch processes 2D time-frequency representations (scalograms) generated
    from ECG signals using Continuous Wavelet Transform.
    """
    
    def __init__(self,
                 num_channels: int = 12,
                 input_height: int = 64,
                 input_width: int = 64,
                 cnn_channels: list = [32, 64, 128, 256],
                 dropout: float = 0.1,
                 output_dim: int = 256):
        """
        Initialize CWT-CNN branch.
        
        Args:
            num_channels (int): Number of input channels (ECG leads)
            input_height (int): Height of input scalogram
            input_width (int): Width of input scalogram
            cnn_channels (list): List of channel sizes for CNN layers
            dropout (float): Dropout rate
            output_dim (int): Output feature dimension
        """
        super(CWT_CNN_Branch, self).__init__()
        
        self.num_channels = num_channels
        self.input_height = input_height
        self.input_width = input_width
        self.output_dim = output_dim
        
        # 2D CNN layers for processing scalograms
        self.cnn_layers = nn.ModuleList()
        in_channels = num_channels
        
        for i, out_channels in enumerate(cnn_channels):
            self.cnn_layers.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(dropout)
            ))
            in_channels = out_channels
        
        # Calculate the spatial dimensions after CNN processing
        # Assuming input size (64, 64), with MaxPool2d stride=2:
        # After each CNN block: (height, width) -> (height/2, width/2)
        current_height, current_width = input_height, input_width
        for _ in range(len(cnn_channels)):
            current_height = current_height // 2
            current_width = current_width // 2
        
        # Adaptive average pooling to fixed size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Calculate the final feature dimension
        final_channels = cnn_channels[-1]
        final_spatial_size = 4 * 4  # 4x4 from adaptive pooling
        final_feature_dim = final_channels * final_spatial_size
        
        # Final projection layers
        self.final_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(final_feature_dim, final_feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(final_feature_dim // 2, final_feature_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(final_feature_dim // 4, output_dim)
        )
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through CWT-CNN branch.
        
        Args:
            x (torch.Tensor): Input CWT scalogram with shape [batch_size, 12, height, width]
            
        Returns:
            torch.Tensor: Feature vector with shape [batch_size, output_dim]
        """
        # Apply CNN layers
        for cnn_layer in self.cnn_layers:
            x = cnn_layer(x)
        
        # Adaptive pooling to fixed size
        x = self.adaptive_pool(x)
        
        # Final projection
        x = self.final_projection(x)
        
        return x


class MultiViewECGModel(nn.Module):
    """
    Complete Multi-View ECG Model combining all four feature extraction branches.
    
    This model integrates the four parallel feature extraction streams and provides
    a unified interface for training and inference.
    """
    
    def __init__(self,
                 signal_length: int = 5000,
                 num_leads: int = 12,
                 num_classes: int = 10,
                 feature_dim: int = 256,
                 dropout: float = 0.1):
        """
        Initialize Multi-View ECG Model.
        
        Args:
            signal_length (int): Length of ECG signal
            num_leads (int): Number of ECG leads
            num_classes (int): Number of output classes
            feature_dim (int): Feature dimension for each branch
            dropout (float): Dropout rate
        """
        super(MultiViewECGModel, self).__init__()
        
        self.signal_length = signal_length
        self.num_leads = num_leads
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        
        # Initialize the four feature extraction branches
        self.cnn_transformer_branch = CNNTransformer_Branch(
            input_dim=signal_length,
            num_leads=num_leads,
            output_dim=feature_dim,
            dropout=dropout
        )
        
        self.gnn_branch = GNN_Branch(
            input_dim=signal_length,
            num_leads=num_leads,
            output_dim=feature_dim,
            dropout=dropout
        )
        
        self.physiological_branch = Physiological_Branch(
            input_dim=32,  # From utils.py
            output_dim=feature_dim,
            dropout=dropout
        )
        
        self.cwt_cnn_branch = CWT_CNN_Branch(
            num_channels=num_leads,
            output_dim=feature_dim,
            dropout=dropout
        )
        
        # Feature fusion layer (simple concatenation for now)
        self.fusion_layer = nn.Sequential(
            nn.Linear(feature_dim * 4, feature_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # Classification head
        self.classifier = nn.Linear(feature_dim, num_classes)
        
    def forward(self, ecg_signals: torch.Tensor, physiological_features: torch.Tensor, cwt_scalograms: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the complete Multi-View model.
        
        Args:
            ecg_signals (torch.Tensor): Raw ECG signals with shape [batch_size, 12, signal_length]
            physiological_features (torch.Tensor): Physiological features with shape [batch_size, 32]
            cwt_scalograms (torch.Tensor): CWT scalograms with shape [batch_size, 12, height, width]
            
        Returns:
            torch.Tensor: Classification logits with shape [batch_size, num_classes]
        """
        # Extract features from each branch
        cnn_transformer_features = self.cnn_transformer_branch(ecg_signals)
        gnn_features = self.gnn_branch(ecg_signals)
        physiological_features_embedded = self.physiological_branch(physiological_features)
        cwt_cnn_features = self.cwt_cnn_branch(cwt_scalograms)
        
        # Concatenate all features
        combined_features = torch.cat([
            cnn_transformer_features,
            gnn_features,
            physiological_features_embedded,
            cwt_cnn_features
        ], dim=1)
        
        # Fusion layer
        fused_features = self.fusion_layer(combined_features)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return logits
    
    def extract_features(self, ecg_signals: torch.Tensor, physiological_features: torch.Tensor, cwt_scalograms: torch.Tensor) -> dict:
        """
        Extract features from each branch without classification.
        
        Args:
            ecg_signals (torch.Tensor): Raw ECG signals with shape [batch_size, 12, signal_length]
            physiological_features (torch.Tensor): Physiological features with shape [batch_size, 32]
            cwt_scalograms (torch.Tensor): CWT scalograms with shape [batch_size, 12, height, width]
            
        Returns:
            dict: Dictionary containing features from each branch
        """
        with torch.no_grad():
            cnn_transformer_features = self.cnn_transformer_branch(ecg_signals)
            gnn_features = self.gnn_branch(ecg_signals)
            physiological_features_embedded = self.physiological_branch(physiological_features)
            cwt_cnn_features = self.cwt_cnn_branch(cwt_scalograms)
            
            return {
                'cnn_transformer': cnn_transformer_features,
                'gnn': gnn_features,
                'physiological': physiological_features_embedded,
                'cwt_cnn': cwt_cnn_features
            }
