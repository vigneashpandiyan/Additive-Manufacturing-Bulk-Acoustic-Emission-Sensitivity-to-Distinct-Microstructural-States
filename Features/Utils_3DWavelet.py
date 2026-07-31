import matplotlib.pyplot as plt
import numpy as np
import pywt
import os
from matplotlib import cm


def ThreeDwaveletplot(data_new, time, scales, folder_name, windowsize, folder_created, lowpass):
    """
    Compute and plot a 3D surface of wavelet power spectrum (CWT).

    Parameters:
        data_new (np.ndarray): 1D signal.
        time (np.ndarray): Time vector.
        scales (np.ndarray): Array of wavelet scales.
        folder_name (str): File name prefix.
        windowsize (int): Number of time samples to use.
        folder_created (str): Folder to save output image.
        lowpass (float): Upper frequency cutoff for plot.
    """
    plt.rcParams.update(plt.rcParamsDefault)

    # Wavelet transform
    waveletname = 'morl'
    dt = time[1] - time[0]
    signal_window = data_new[:windowsize]
    coefficients, frequencies = pywt.cwt(
        signal_window, scales, waveletname, dt)
    power = abs(coefficients)

    # Frequency filtering (lowpass)
    period = 1. / frequencies
    mask = frequencies < lowpass
    frequencies = frequencies[mask]
    power = power[mask, :]

    # Time mesh
    time = time[:windowsize]
    timeplot, freqplot = np.meshgrid(time, frequencies)

    print('[INFO] Power shape:', power.shape)

    # Create 3D surface plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    plt.rcParams['agg.path.chunksize'] = power.size

    surf = ax.plot_surface(
        timeplot, freqplot, power,
        cmap=cm.Spectral,
        linewidth=0,
        rstride=10, cstride=10,
        antialiased=True,
        vmin=np.min(power),
        vmax=np.max(power),
        alpha=0.6
    )

    # Axis and labels
    ax.invert_xaxis()
    ax.set_xlabel('Time (sec)', fontsize=20, labelpad=15)
    ax.set_ylabel('Frequency (Hz)', fontsize=20, labelpad=15)
    ax.set_zlabel('Power', fontsize=20, rotation=90, labelpad=10)
    ax.view_init(azim=20, elev=32)

    # Aesthetics: transparent panes and grid
    ax.set_facecolor('white')
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis._axinfo["grid"]['color'] = (1, 1, 1, 0)

    # Tick formatting
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    # Colorbar
    cb = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    cb.set_label(label='Energy Intensity', fontsize=20)
    cb.ax.tick_params(labelsize=20)

    # Title & Save
    plt.title('3D Wavelet Plot', fontsize=22)
    plt.tight_layout()
    filename = f"{folder_name}_Wavelet3D.png"
    save_path = os.path.join(folder_created, filename)
    plt.savefig(save_path, bbox_inches='tight', dpi=100)
    print(f"[SAVED] {save_path}")

    plt.show()
    plt.clf()
    plt.close(fig)

    # Clean up
    del timeplot, freqplot, power
