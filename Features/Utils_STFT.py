import matplotlib.pyplot as plt
import numpy as np
import os


def STFT(data_new, time, plotname, windowsize, path, lowpass):
    """
    Compute and plot the STFT (Spectrogram) of a signal.

    Parameters:
        data_new (np.ndarray): 1D signal array.
        time (np.ndarray): Time vector.
        plotname (str): Filename prefix for saved plot.
        windowsize (int): Used for chunking (visual quality).
        path (str): Directory to save output.
        lowpass (float): Max frequency for y-axis display.
    """
    plt.rcParams.update(plt.rcParamsDefault)

    # Sampling frequency from time array
    dt = time[1] - time[0]
    Fs = int(1.0 / dt)
    signal_window = data_new[:len(time)]  # Ensure same length

    fig, ax = plt.subplots(figsize=(12, 7))

    # Spectrogram computation
    Pxx, freqs, bins, im = ax.specgram(
        signal_window, Fs=Fs, NFFT=5000, noverlap=4500, cmap="rainbow")

    plt.rcParams['agg.path.chunksize'] = windowsize
    fig.patch.set_visible(True)

    # Axis formatting
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.yaxis.offsetText.set_fontsize(20)
    ax.xaxis.offsetText.set_fontsize(20)
    ax.set_ylim(0, lowpass)

    # Colorbar
    cb = plt.colorbar(im)
    cb.set_label(label='Intensity', fontsize=20)
    cb.ax.tick_params(labelsize=20)

    # Title and labels
    plt.suptitle('Spectrogram', fontsize=22)
    ax.set_xlabel('Time (sec)', fontsize=20)
    ax.set_ylabel('Frequency (Hz)', fontsize=20)

    # Save
    save_path = os.path.join(path, f"{plotname}_Spectrogram.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=100)
    print(f"[SAVED] {save_path}")

    plt.show()
    plt.clf()
    plt.close(fig)
