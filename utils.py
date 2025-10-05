"""
Utility functions for multi-view ECG feature extraction.

This module contains helper functions for extracting physiological features 
and performing continuous wavelet transforms on ECG signals for the multi-view
cardiovascular disease detection framework.
"""

import torch
import numpy as np
import neurokit2 as nk
import pywt
from typing import Tuple, Optional
import warnings

# Suppress neurokit2 warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning, module='neurokit2')


def extract_physiological_features(ecg_batch: torch.Tensor, sampling_rate: int = 500) -> torch.Tensor:
    """
    Extract comprehensive physiological features from a batch of 12-lead ECG signals.
    
    This function processes ECG signals to extract clinically relevant features including:
    - Heart Rate Variability (HRV) features (time and frequency domain)
    - ECG delineation features (QRS duration, PR interval, QT interval)
    - Morphological features (amplitude, duration measurements)
    
    Args:
        ecg_batch (torch.Tensor): Batch of ECG signals with shape [batch_size, 12, signal_length]
        sampling_rate (int): Sampling rate of the ECG signals in Hz (default: 500)
        
    Returns:
        torch.Tensor: Feature tensor with shape [batch_size, num_phys_features]
                     Returns zero-filled tensor if feature extraction fails
    """
    batch_size = ecg_batch.shape[0]
    feature_list = []
    
    for i in range(batch_size):
        # Extract Lead II (index 1) for physiological analysis
        lead_ii = ecg_batch[i, 1, :].cpu().numpy()
        
        try:
            # Initialize feature vector
            features = []
            
            # 1. Heart Rate Variability (HRV) Features
            try:
                # Extract R-peaks for HRV analysis
                rpeaks, _ = nk.ecg_peaks(lead_ii, sampling_rate=sampling_rate)
                rr_intervals = nk.ecg_rate(rpeaks, sampling_rate=sampling_rate, desired_length=len(lead_ii))
                
                # Time domain HRV features
                hrv_time = nk.hrv_time(rpeaks, sampling_rate=sampling_rate)
                if hrv_time is not None and not hrv_time.empty:
                    features.extend([
                        float(hrv_time['HRV_RMSSD'].iloc[0]) if 'HRV_RMSSD' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_SDNN'].iloc[0]) if 'HRV_SDNN' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_SDSD'].iloc[0]) if 'HRV_SDSD' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_CVNN'].iloc[0]) if 'HRV_CVNN' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_CVSD'].iloc[0]) if 'HRV_CVSD' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_MeanNN'].iloc[0]) if 'HRV_MeanNN' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_MedianNN'].iloc[0]) if 'HRV_MedianNN' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_MadNN'].iloc[0]) if 'HRV_MadNN' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_MCVNN'].iloc[0]) if 'HRV_MCVNN' in hrv_time.columns else 0.0,
                        float(hrv_time['HRV_IQRNN'].iloc[0]) if 'HRV_IQRNN' in hrv_time.columns else 0.0,
                    ])
                else:
                    features.extend([0.0] * 10)
                
                # Frequency domain HRV features
                hrv_freq = nk.hrv_frequency(rpeaks, sampling_rate=sampling_rate)
                if hrv_freq is not None and not hrv_freq.empty:
                    features.extend([
                        float(hrv_freq['HRV_VLF'].iloc[0]) if 'HRV_VLF' in hrv_freq.columns else 0.0,
                        float(hrv_freq['HRV_LF'].iloc[0]) if 'HRV_LF' in hrv_freq.columns else 0.0,
                        float(hrv_freq['HRV_HF'].iloc[0]) if 'HRV_HF' in hrv_freq.columns else 0.0,
                        float(hrv_freq['HRV_LFHF'].iloc[0]) if 'HRV_LFHF' in hrv_freq.columns else 0.0,
                        float(hrv_freq['HRV_LFn'].iloc[0]) if 'HRV_LFn' in hrv_freq.columns else 0.0,
                        float(hrv_freq['HRV_HFn'].iloc[0]) if 'HRV_HFn' in hrv_freq.columns else 0.0,
                    ])
                else:
                    features.extend([0.0] * 6)
                    
            except Exception:
                # If HRV analysis fails, add zeros
                features.extend([0.0] * 16)
            
            # 2. ECG Delineation Features
            try:
                # Extract P, Q, R, S, T peaks and boundaries
                delineate = nk.ecg_delineate(lead_ii, rpeaks, sampling_rate=sampling_rate)
                
                # QRS duration (in ms)
                if 'ECG_R_Onsets' in delineate and 'ECG_R_Offsets' in delineate:
                    r_onsets = delineate['ECG_R_Onsets']
                    r_offsets = delineate['ECG_R_Offsets']
                    if len(r_onsets) > 0 and len(r_offsets) > 0:
                        qrs_durations = [(r_offsets[j] - r_onsets[j]) * 1000 / sampling_rate 
                                       for j in range(min(len(r_onsets), len(r_offsets)))]
                        qrs_duration = np.mean(qrs_durations) if qrs_durations else 0.0
                    else:
                        qrs_duration = 0.0
                else:
                    qrs_duration = 0.0
                
                # PR interval (in ms)
                if 'ECG_P_Onsets' in delineate and 'ECG_R_Onsets' in delineate:
                    p_onsets = delineate['ECG_P_Onsets']
                    r_onsets = delineate['ECG_R_Onsets']
                    if len(p_onsets) > 0 and len(r_onsets) > 0:
                        pr_intervals = [(r_onsets[j] - p_onsets[j]) * 1000 / sampling_rate 
                                      for j in range(min(len(p_onsets), len(r_onsets)))]
                        pr_interval = np.mean(pr_intervals) if pr_intervals else 0.0
                    else:
                        pr_interval = 0.0
                else:
                    pr_interval = 0.0
                
                # QT interval (in ms)
                if 'ECG_T_Offsets' in delineate and 'ECG_R_Onsets' in delineate:
                    t_offsets = delineate['ECG_T_Offsets']
                    r_onsets = delineate['ECG_R_Onsets']
                    if len(t_offsets) > 0 and len(r_onsets) > 0:
                        qt_intervals = [(t_offsets[j] - r_onsets[j]) * 1000 / sampling_rate 
                                      for j in range(min(len(t_offsets), len(r_onsets)))]
                        qt_interval = np.mean(qt_intervals) if qt_intervals else 0.0
                    else:
                        qt_interval = 0.0
                else:
                    qt_interval = 0.0
                
                features.extend([qrs_duration, pr_interval, qt_interval])
                
            except Exception:
                # If delineation fails, add zeros
                features.extend([0.0] * 3)
            
            # 3. Basic Signal Statistics
            features.extend([
                float(np.mean(lead_ii)),           # Mean amplitude
                float(np.std(lead_ii)),            # Standard deviation
                float(np.max(lead_ii)),            # Maximum amplitude
                float(np.min(lead_ii)),            # Minimum amplitude
                float(np.ptp(lead_ii)),            # Peak-to-peak amplitude
                float(np.var(lead_ii)),            # Variance
            ])
            
            # 4. Heart Rate Features
            try:
                heart_rate = nk.ecg_rate(rpeaks, sampling_rate=sampling_rate, desired_length=len(lead_ii))
                features.extend([
                    float(np.mean(heart_rate)),    # Mean heart rate
                    float(np.std(heart_rate)),     # Heart rate variability
                    float(np.max(heart_rate)),     # Maximum heart rate
                    float(np.min(heart_rate)),     # Minimum heart rate
                ])
            except Exception:
                features.extend([0.0] * 4)
            
            # 5. Additional Morphological Features
            try:
                # Calculate signal energy
                signal_energy = float(np.sum(lead_ii ** 2))
                # Calculate signal power
                signal_power = float(np.mean(lead_ii ** 2))
                # Calculate zero crossings
                zero_crossings = float(np.sum(np.diff(np.sign(lead_ii)) != 0))
                
                features.extend([signal_energy, signal_power, zero_crossings])
                
            except Exception:
                features.extend([0.0] * 3)
            
            # Ensure we have exactly 32 features
            if len(features) < 32:
                features.extend([0.0] * (32 - len(features)))
            elif len(features) > 32:
                features = features[:32]
                
            feature_list.append(features)
            
        except Exception as e:
            # If all feature extraction fails, return zero-filled vector
            print(f"Warning: Feature extraction failed for sample {i}: {e}")
            feature_list.append([0.0] * 32)
    
    return torch.tensor(feature_list, dtype=torch.float32)


def perform_cwt(ecg_batch: torch.Tensor, 
                wavelet: str = 'morl', 
                scales: Optional[np.ndarray] = None,
                output_size: Tuple[int, int] = (64, 64)) -> torch.Tensor:
    """
    Perform Continuous Wavelet Transform (CWT) on a batch of 12-lead ECG signals.
    
    This function generates time-frequency representations (scalograms) for each lead
    of the ECG signal, creating a multi-channel image suitable for 2D CNN processing.
    
    Args:
        ecg_batch (torch.Tensor): Batch of ECG signals with shape [batch_size, 12, signal_length]
        wavelet (str): Wavelet type for CWT (default: 'morl' for Morlet wavelet)
        scales (np.ndarray, optional): Array of scales for CWT. If None, auto-generated
        output_size (Tuple[int, int]): Target size for resizing scalograms (default: (64, 64))
        
    Returns:
        torch.Tensor: CWT scalogram tensor with shape [batch_size, 12, height, width]
    """
    batch_size, num_leads, signal_length = ecg_batch.shape
    
    # Auto-generate scales if not provided
    if scales is None:
        # Generate scales from 1 to 64 for good frequency resolution
        scales = np.arange(1, 65)
    
    scalogram_list = []
    
    for i in range(batch_size):
        lead_scalograms = []
        
        for lead_idx in range(num_leads):
            signal = ecg_batch[i, lead_idx, :].cpu().numpy()
            
            try:
                # Perform CWT
                cwt_coeffs, _ = pywt.cwt(signal, scales, wavelet, sampling_period=1.0)
                
                # Take absolute value to get magnitude
                cwt_magnitude = np.abs(cwt_coeffs)
                
                # Normalize to [0, 1] range
                cwt_normalized = (cwt_magnitude - np.min(cwt_magnitude)) / (
                    np.max(cwt_magnitude) - np.min(cwt_magnitude) + 1e-8
                )
                
                # Resize to target output size
                from scipy.ndimage import zoom
                zoom_factors = (output_size[0] / cwt_normalized.shape[0], 
                              output_size[1] / cwt_normalized.shape[1])
                cwt_resized = zoom(cwt_normalized, zoom_factors, order=1)
                
                lead_scalograms.append(cwt_resized)
                
            except Exception as e:
                # If CWT fails, create zero-filled scalogram
                print(f"Warning: CWT failed for batch {i}, lead {lead_idx}: {e}")
                lead_scalograms.append(np.zeros(output_size))
        
        # Stack all leads for this sample
        sample_scalogram = np.stack(lead_scalograms, axis=0)  # Shape: (12, height, width)
        scalogram_list.append(sample_scalogram)
    
    # Convert to tensor
    scalogram_tensor = torch.tensor(np.stack(scalogram_list, axis=0), dtype=torch.float32)
    
    return scalogram_tensor


def normalize_ecg_batch(ecg_batch: torch.Tensor) -> torch.Tensor:
    """
    Normalize ECG batch to zero mean and unit variance per lead.
    
    Args:
        ecg_batch (torch.Tensor): Batch of ECG signals with shape [batch_size, 12, signal_length]
        
    Returns:
        torch.Tensor: Normalized ECG batch with same shape
    """
    # Calculate mean and std across the signal length dimension for each lead
    mean = ecg_batch.mean(dim=2, keepdim=True)  # Shape: [batch_size, 12, 1]
    std = ecg_batch.std(dim=2, keepdim=True)    # Shape: [batch_size, 12, 1]
    
    # Avoid division by zero
    std = torch.clamp(std, min=1e-8)
    
    # Normalize
    normalized = (ecg_batch - mean) / std
    
    return normalized


def create_learnable_adjacency_matrix(num_leads: int = 12, 
                                    initialization: str = 'random') -> torch.Tensor:
    """
    Create a learnable adjacency matrix for GNN processing of ECG leads.
    
    Args:
        num_leads (int): Number of ECG leads (default: 12)
        initialization (str): Initialization method ('random', 'identity', 'uniform')
        
    Returns:
        torch.Tensor: Learnable adjacency matrix with shape [num_leads, num_leads]
    """
    if initialization == 'identity':
        adj_matrix = torch.eye(num_leads)
    elif initialization == 'uniform':
        adj_matrix = torch.ones(num_leads, num_leads) / num_leads
    else:  # random
        adj_matrix = torch.randn(num_leads, num_leads)
        # Make it symmetric (undirected graph)
        adj_matrix = (adj_matrix + adj_matrix.T) / 2
        # Apply softmax to make it a valid adjacency matrix
        adj_matrix = torch.softmax(adj_matrix, dim=1)
    
    return adj_matrix


def get_feature_dimensions() -> dict:
    """
    Get the output dimensions for each feature extraction branch.
    
    Returns:
        dict: Dictionary containing feature dimensions for each branch
    """
    return {
        'cnn_transformer': 256,    # CNN-Transformer branch output size
        'gnn': 256,               # GNN branch output size
        'physiological': 256,     # Physiological branch output size
        'cwt_cnn': 256,          # CWT-CNN branch output size
        'physiological_input': 32, # Input size for physiological features
    }
