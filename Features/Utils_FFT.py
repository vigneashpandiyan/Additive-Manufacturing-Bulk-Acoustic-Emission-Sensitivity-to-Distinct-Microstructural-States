
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import seaborn as sns
import matplotlib.patches as mpatches
import os


def Frequencyplot(rawspace, folder_name, windowsize, folder_created, sample_rate):
    """
    Compute and plot the power spectral density (PSD) of a signal using Welch's method,
    and shade specific frequency bands.

    Parameters:
        rawspace (np.ndarray): 1D signal.
        folder_name (str): Prefix for saved file.
        windowsize (int): Window size (for plotting chunk management).
        folder_created (str): Output directory.
        sample_rate (int): Sampling rate of the signal.
    """
    data_new = rawspace
    win = 4 * sample_rate  # Large segment for smoother PSD
    freqs, psd = signal.welch(data_new, sample_rate, nperseg=win)

    # Plot setup
    sns.set(font_scale=1, style='white')
    fig, ax = plt.subplots(figsize=(12, 7))
    plt.rcParams['agg.path.chunksize'] = windowsize
    ax.plot(freqs, psd, color='k', lw=0.5)

    # Frequency band definitions (0–750 kHz)
    bands = [
        (0, 150000, 'blue', '0–150 kHz'),
        (150000, 300000, 'red', '150–300 kHz'),
        (300000, 450000, 'yellow', '300–450 kHz'),
        (450000, 600000, 'green', '450–600 kHz'),
        (600000, 750000, 'orange', '600–750 kHz')
    ]

    # Shading each frequency band
    for (start, end, color, label) in bands:
        idx = np.logical_and(freqs >= start, freqs <= end)
        ax.fill_between(freqs, psd, where=idx, color=color,
                        alpha=0.6, label=label)

    # Axis scaling
    ylimit = psd.max() + 0.1 * psd.max()
    plt.ylim([0, ylimit])

    # Final plot formatting
    plt.suptitle('Frequency Plot', fontsize=25)
    ax.legend(prop={'size': 16})
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.yaxis.offsetText.set_fontsize(20)
    ax.xaxis.offsetText.set_fontsize(20)

    ax.set_xlabel('Frequency (Hz)', fontsize=20)
    ax.set_ylabel('Power Spectral Density', fontsize=20)

    # Save the figure
    graphname = f"{folder_name}_Frequency.png"
    save_path = os.path.join(folder_created, graphname)
    plt.savefig(save_path, bbox_inches='tight', dpi=100)
    print(f"[SAVED] {save_path}")
    plt.show()
    plt.clf()
    plt.close(fig)

    del freqs, psd
