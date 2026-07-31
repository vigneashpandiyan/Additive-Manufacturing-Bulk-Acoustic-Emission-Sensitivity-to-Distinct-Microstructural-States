import os
import matplotlib.pyplot as plt
import pywt
import numpy as np


def TwoDwavelet(data_new, time, scales, folder_name, windowsize, folder_created):
    """
    Compute and plot the 2D continuous wavelet transform for a given signal.

    Parameters:
        data_new (np.ndarray): 1D signal (time-series)
        time (np.ndarray): time vector
        scales (np.ndarray): wavelet scales
        folder_name (str): label or identifier for output file
        windowsize (int): number of points to use from the signal
        folder_created (str): path to save the figure
    """
    print("[INFO] Signal shape:", data_new.shape)

    signal_window = data_new[:windowsize]
    waveletname = 'morl'
    dt = time[1] - time[0]

    coefficients, frequencies = pywt.cwt(
        signal_window, scales, waveletname, dt)
    power = abs(coefficients)

    print("[INFO] Power range:", np.min(power), "to", np.max(power))

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.contourf(time[:windowsize], frequencies,
                     power, cmap=plt.cm.rainbow)

    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.set_xlim(0, time[windowsize - 1])

    ax.set_xlabel('Time (sec)', fontsize=20)
    ax.set_ylabel('Frequency (Hz)', fontsize=20)

    cb = plt.colorbar(im)
    cb.set_label('Intensity', fontsize=20)
    cb.ax.tick_params(labelsize=20)

    plt.suptitle('2D Wavelet plot', fontsize=20)

    graphname = f"{folder_name}_Wavelet2D.png"
    save_path = os.path.join(folder_created, graphname)
    plt.savefig(save_path, bbox_inches='tight')
    print(f"[SAVED] {save_path}")

    plt.show()
    plt.clf()
    plt.close(fig)
