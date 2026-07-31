# -*- coding: utf-8 -*-
"""
@author: vpsora
contact: vigneashwara.solairajapandiyan@utu.fi, vigneashpandiyan@gmail.com
"""

# %%
# Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns
try:
    import joypy
except ImportError:
    joypy = None
from matplotlib import cm, colors

from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
import matplotlib as mpl

# %%
# Global font settings
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 10,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.titlesize': 12,
    'figure.dpi': 200
})

sns.set_theme(style="white", font='DejaVu Sans', font_scale=1)


# %%
def kdeplot(data, feature, path_, label_custom, xlabel=None, ylabel='Probability Density'):
    fig, ax = plt.subplots(figsize=(5, 3.5), dpi=800)
    new_columns = list(data.columns)
    new_columns[-1] = 'target'
    data.columns = new_columns
    data = data.sample(frac=1.0)
    classes = np.unique(data.target)
    palette_colors = [cm.rainbow(v) for v in np.linspace(0, 1, len(classes))]

    for j in range(len(classes)):
        data_1 = data[data.target == j].drop('target', axis=1)
        sns.kdeplot(data_1['Feature'], fill=True,
                    alpha=0.9, color=palette_colors[j], label=label_custom[j], ax=ax)

    ax.set_title(feature, fontsize=11)
    ax.set_xlabel(xlabel if xlabel else feature, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(title='Microstructural State', fontsize=8, title_fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature} kdeplot Distribution.png'), bbox_inches='tight')
    return fig


def hist(data, feature, path_, label_custom, xlabel=None, ylabel='Count'):
    fig, ax = plt.subplots(figsize=(5, 3.5), dpi=800)
    new_columns = list(data.columns)
    new_columns[-1] = 'target'
    data.columns = new_columns
    data = data.sample(frac=1.0)
    classes = np.unique(data.target)
    palette_colors = [cm.rainbow(v) for v in np.linspace(0, 1, len(classes))]

    for j in range(len(classes)):
        data_1 = data[data.target == j].drop('target', axis=1)
        ax.hist(data_1['Feature'], alpha=0.9, bins=50,
                color=palette_colors[j], label=label_custom[j])

    ax.set_title(feature, fontsize=11)
    ax.set_xlabel(xlabel if xlabel else feature, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(title='Microstructural State', fontsize=8, title_fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature} hist Distribution.png'), bbox_inches='tight')
    return fig


def violinplot(data, feature, path_, xlabel='Microstructural State', ylabel=None):
    data.columns = list(data.columns[:-1]) + ['target']
    data = data.sample(frac=1.0)

    fig, ax = plt.subplots(figsize=(5, 3.5), dpi=800)
    classes = np.unique(data.target)
    palette_colors = [cm.rainbow(v) for v in np.linspace(0, 1, len(classes))]
    sns.violinplot(x="target", y="Feature", data=data, ax=ax, palette=palette_colors, hue="target", legend=False)

    ax.set_title(f'{feature} Distribution', fontsize=11)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel if ylabel else feature, fontsize=10)
    ax.tick_params(labelsize=9)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature} violinplot.png'), bbox_inches='tight')
    return fig



def boxplot(data, feature, path_, xlabel='Microstructural State', ylabel=None):
    data.columns = list(data.columns[:-1]) + ['target']
    data = data.sample(frac=1.0)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=800)
    sns.boxplot(x="target", y="Feature", data=data, ax=ax, palette=cm.rainbow(
        np.linspace(0, 1, len(np.unique(data.target)))))
    ax.set_title(f'{feature} Distribution')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel if ylabel else feature)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature} boxplot.png'), bbox_inches='tight')
    return fig


def Histplotsplit(data, feature, path_, xlabel=None, ylabel='Probability Density'):
    data.columns = list(data.columns[:-1]) + ['target']
    data = data.sample(frac=1.0)
    classes = np.unique(data.target)
    color = iter(cm.rainbow(np.linspace(0, 1, len(classes))))

    fig5, axes = plt.subplots(len(classes), 1, figsize=(
        5, 1.8 * len(classes)), dpi=800, sharex=True, sharey=True)

    if len(classes) == 1:
        axes = [axes]

    for ax, target in zip(axes, classes):
        c = next(color)
        x = data.loc[data.target == target, 'Feature']
        ax.hist(x, alpha=0.7, bins=50, density=True,
                stacked=True, label=str(target), color=c)
        sns.kdeplot(x, fill=True, alpha=.5, color=c, label=str(target), ax=ax)
        ax.set_title(f'State: {target}')
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel if xlabel else feature)
        ax.legend()

    plt.suptitle(feature)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature} Histplotsplit.png'), bbox_inches='tight')
    return fig5


def barplot(data, feature, path_, xlabel='Microstructural State', ylabel=None):
    data.columns = list(data.columns[:-1]) + ['target']
    data = data.sample(frac=1.0)

    fig6, ax = plt.subplots(figsize=(6, 4), dpi=800)
    sns.barplot(x="target", y="Feature", data=data, ax=ax, palette=cm.rainbow(np.linspace(
        0, 1, len(np.unique(data.target)))), errorbar='sd', capsize=0.1)
    ax.set_title(f'Mean {feature} (± SD)')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel if ylabel else feature)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature} Barplot.png'), bbox_inches='tight')
    return fig6


def ridgeplot(data, feature, path_, xlabel=None):
    if joypy is None:
        print("[WARNING] joypy package not installed. Skipping ridgeplot.")
        return None
    data.columns = list(data.columns[:-1]) + ['target']

    data = data.sample(frac=1.0)
    fig6, axes = joypy.joyplot(data, by="target", figsize=(8, 6), overlap=2, bins=20, linecolor="black",
                               legend=False, colormap=colors.ListedColormap(cm.rainbow(np.linspace(0, 1, len(np.unique(data.target))))))
    plt.xlabel(xlabel if xlabel else feature)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature} Ridge.png'), bbox_inches='tight')
    return fig6


def kdeplotsplit(data, feature, path_, xlabel=None, ylabel='Probability Density'):
    data.columns = list(data.columns[:-1]) + ['target']
    data = data.sample(frac=1.0)
    global_min = data['Feature'].min()
    global_max = data['Feature'].max()
    classes = np.unique(data['target'])
    color = iter(cm.rainbow(np.linspace(0, 1, len(classes))))
    n_cols = 2
    n_rows = (len(classes) + 1) // n_cols

    fig5 = plt.figure(figsize=(7, 2.2 * n_rows), dpi=800)
    gs = GridSpec(n_rows, n_cols, figure=fig5)
    axes = []

    for i, target in enumerate(classes):
        ax = fig5.add_subplot(gs[i // n_cols, i % n_cols])
        ax.set_xlabel(xlabel if xlabel else feature)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis='both', labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axes.append(ax)
        c = next(color)
        x = data.loc[data['target'] == target, 'Feature']
        sns.kdeplot(x, fill=True, alpha=.7, color=c, label=str(target), ax=ax)
        ax.set_title(f"State: {target}")
        ax.set_xlim(global_min, global_max)
        ax.legend()

    fig5.subplots_adjust(hspace=0.4, wspace=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(
        path_, f'{feature}_kdeplotsplit.png'), bbox_inches='tight')
    return fig5

