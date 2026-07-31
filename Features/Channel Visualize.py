# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 14:47:43 2025
@author: vpsora

This script generates 2D Wavelet, FFT, STFT, and 3D Wavelet visualizations
for one representative signal from each class (316L-50Cu and 316L-60Cu).
"""

import os
import numpy as np
from Utils_2DWavelet import TwoDwavelet
from Utils_FFT import Frequencyplot
from Utils_STFT import STFT
from Utils_3DWavelet import ThreeDwaveletplot

# ==== Setup paths ====
base_dir = os.getcwd()
folder_created = os.path.join(base_dir, 'Visualization')
os.makedirs(folder_created, exist_ok=True)
print(f"[INFO] Output directory: {folder_created}")

# ==== Parameters ====
window_size = 2500
sampling_rate = 1_500_000  # 1.5 MHz
time_vector = np.linspace(0, window_size / sampling_rate, window_size)
scales = np.arange(1, 128)

# ==== Load data ====
class_path = r'C:\Cloud\GitLab\Additive-Manufacturing-LPBF-Cu-Neutron\Step 3_\Data\classspace.npy'
raw_path = r'C:\Cloud\GitLab\Additive-Manufacturing-LPBF-Cu-Neutron\Step 3_\Data\rawspace.npy'

try:
    Y = np.load(class_path, allow_pickle=True)
    X = np.load(raw_path, allow_pickle=True)
    if Y.ndim == 2:
        Y = Y.flatten()
    print(f"[DATA] Loaded: rawshape = {X.shape}, classshape = {Y.shape}")
except Exception as e:
    raise RuntimeError(f"[ERROR] Failed to load .npy files: {e}")

# ==== Class mapping ====
class_labels = {
    0: "316L-50Cu",
    1: "316L-60Cu"
}

# ==== Select one sample per class ====
classes = np.unique(Y)
print(f"[INFO] Classes found: {classes}")

np.random.seed(55)
selected_indices = [np.random.choice(np.where(Y == c)[0]) for c in classes]

X_selected = X[selected_indices]
Y_selected = Y[selected_indices]

# ==== Visualization ====
for idx, (x, y) in enumerate(zip(X_selected, Y_selected)):
    label_str = f"{class_labels[y]}_Sample{idx}"
    print(f"\n[PROCESSING] {label_str} - Index: {selected_indices[idx]}")

    TwoDwavelet(
        data_new=x,
        time=time_vector,
        scales=scales,
        folder_name=label_str,
        windowsize=window_size,
        folder_created=folder_created
    )

    Frequencyplot(
        rawspace=x,
        folder_name=label_str,
        windowsize=window_size,
        folder_created=folder_created,
        sample_rate=sampling_rate
    )

    STFT(
        data_new=x,
        time=time_vector,
        plotname=label_str,
        windowsize=window_size,
        path=folder_created,
        lowpass=sampling_rate // 2
    )

    ThreeDwaveletplot(
        data_new=x,
        time=time_vector,
        scales=scales,
        folder_name=label_str,
        windowsize=window_size,
        folder_created=folder_created,
        lowpass=750_000
    )
