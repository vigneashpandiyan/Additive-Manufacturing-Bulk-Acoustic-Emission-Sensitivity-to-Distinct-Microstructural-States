# -*- coding: utf-8 -*-
"""
@author: vpsora
contact: vigneashwara.solairajapandiyan@utu.fi,vigneashpandiyan@gmail.com

"""
# %%
# Libraries to import
import numpy as np
import scipy.signal as signal
from Utils.Utils_freqfeatures import *
import os

import pandas as pd

print(np.__version__)

# %%
# Get the path of the current working directory
file = os.path.join(os.getcwd(), os.listdir(os.getcwd())[0])
total_path = os.path.dirname(file)
print("Working base path:", total_path)

# === Parameters ===
folder_name = 'Windowed'
sample_rate = 1500000
windowsize = 5000
N = windowsize
t0 = 0
dt = 1 / sample_rate
time = np.arange(0, N) * dt + t0

# Define frequency band size if not defined inside Freqfunction
band_size = 6  # Example value; modify as needed

# %%
# Create a folder to save the data
path_ = os.path.join(total_path, folder_name)
print("Saving outputs to folder:", path_)

try:
    os.makedirs(path_, exist_ok=True)
    print("Directory created....")
except OSError as error:
    print("Directory already exists....")

# %%
# Load dataset
dataset_path = r'C:\Cloud\GitLab\Additive-Manufacturing-LPBF-Cu-Neutron\Step 3_\Data'
dataset_name = 'rawspace.npy'
dataset_label = 'classspace.npy'

print("Loading dataset from:", dataset_path)
rawspace = np.load(os.path.join(dataset_path, dataset_name))
classspace = np.load(os.path.join(dataset_path, dataset_label))

# Normalize the dataset
rawspace = normalize_to_minus_one(rawspace)

# Extract features in frequency domain
featurespace = Freqfunction(rawspace, sample_rate, band_size)
featurespace = np.squeeze(np.asarray(featurespace))

# === Save FFT feature space ===
featurefile = os.path.join(path_, f'Feature_FFT_{windowsize}.npy')
np.save(featurefile, featurespace, allow_pickle=True)

# === Save class labels ===
classfile = os.path.join(path_, f'classspace_{windowsize}.npy')
np.save(classfile, classspace, allow_pickle=True)

print("\n✔ Frequency feature file saved:", featurefile)
print("✔ Class labels saved:", classfile)
