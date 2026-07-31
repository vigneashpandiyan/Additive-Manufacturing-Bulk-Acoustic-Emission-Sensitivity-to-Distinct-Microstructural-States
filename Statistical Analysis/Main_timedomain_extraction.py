# -*- coding: utf-8 -*-
"""
@author: vpsora
contact: vigneashwara.solairajapandiyan@utu.fi,vigneashpandiyan@gmail.com


"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Utils.Utils_timefeatures import *
import os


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
# Load raw + label data
dataset_path = r'C:\Cloud\GitLab\Additive-Manufacturing-LPBF-Cu-Neutron\Step 3_\Data'
rawspace = np.load(os.path.join(dataset_path, 'rawspace.npy'))
classspace = np.load(os.path.join(dataset_path, 'classspace.npy'))

print("Loaded rawspace shape:", rawspace.shape)
print("Loaded classspace shape:", classspace.shape)

# === Normalize rawspace
rawspace = normalize_to_minus_one(rawspace)
rawspace_ = np.squeeze(np.asarray(rawspace))

# === Save normalized raw data
raw_file = os.path.join(path_, f'Normalised_rawspace_{windowsize}.npy')
np.save(raw_file, rawspace_, allow_pickle=True)

# === Save class labels
class_file = os.path.join(path_, f'classspace_{windowsize}.npy')
np.save(class_file, classspace, allow_pickle=True)

# === Extract features in time domain
featurespace = Timefunction(rawspace_, windowsize)
featurespace = np.squeeze(np.asarray(featurespace))

# === Save feature space
feature_file = os.path.join(path_, f'Featurespace_{windowsize}.npy')
np.save(feature_file, featurespace, allow_pickle=True)

print("\n✔ All files saved to:", path_)
print(" -", os.path.basename(raw_file))
print(" -", os.path.basename(class_file))
print(" -", os.path.basename(feature_file))
