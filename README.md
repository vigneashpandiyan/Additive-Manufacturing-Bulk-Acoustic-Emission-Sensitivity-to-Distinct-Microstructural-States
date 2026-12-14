# Bulk Acoustic Emission Indicators of Microstructure Evolution During LPBF Processing of Steel-Copper Mixture Structures

![Publication accepted](https://img.shields.io/badge/Publication-Accepted-brightgreen)
![Journal](https://img.shields.io/badge/Journal-JMRT-blue)
![Python](https://img.shields.io/badge/Python-3.x-3776AB)
![Research](https://img.shields.io/badge/Research-Additive%20Manufacturing-orange)

This repository contains acoustic emission (AE) recordings, saved features and one Python script for plotting results from steel–copper mixtures fabricated by laser powder bed fusion (LPBF).

## 📄 Publication

The *Journal of Materials Research and Technology* (Elsevier) accepted this article on **14 December 2026**. DOI pending.

Antonios Baganis, Vigneashwara Pandiyan, Efthymios Polatidis, Miroslav Smid, Michal Jambor, Jan Čapek, Shieren Sumarli, Florencia Malamud, Eliška Šiška Virágová, Matteo Busi, Ulrich Lienert, and Christian Leinenbach

## 🔬 Research Overview

Steel–copper structures combine the mechanical strength of stainless steel with the thermal and electrical conductivity of copper alloys. During LPBF, rapid solidification influences which phases form and how susceptible the material is to cracking.

Can acoustic signals recorded during printing reveal differences in the resulting microstructure? We investigated this question by comparing the acoustic frequency distributions of two 316L stainless steel–CuCrZr powder mixtures with phase measurements from synchrotron diffraction.

## 🎯 Research Objectives

- Characterise the structure-borne acoustic signals produced by each mixture.
- Extract time-domain and frequency-domain features from individual scan tracks.
- Investigate how acoustic energy varies across frequency bands and how these differences relate to phase composition.
- Evaluate the potential of AE for in-situ microstructure monitoring.

## 🧪 Materials and Experimental Investigation

### Experimental Setup

We tested two powder mixtures, 316L–50Cu (label 0) with 50 wt.% 316L stainless steel and 50 wt.% CuCrZr, and 316L–60Cu (label 1) with 40 wt.% 316L stainless steel and 60 wt.% CuCrZr. The build plate has a dedicated sensor seat directly beneath the melt zone. A spring-loaded fixture maintains contact between the sensor and the plate as the temperature changes.

![LPBF process zone and acoustic detector mounted to the baseplate](readme-images/1.JPG)

**README Figure 1. Acoustic monitoring during laser powder bed fusion (LPBF).** The customised LPBF machine at the Paul Scherrer Institute (PSI) is shown with its vertical translation stage and process zone. The Vallen VS370-A3 sensor mounted beneath the build plate records structure-borne acoustic emissions during printing.

### Acoustic Emission Acquisition

The Vallen VS370-A3 sensor has a nominal operating range of **70–650 kHz**. Signals were sampled at **1.5 MHz**. The laser trigger identified the intervals when the laser was active, allowing individual scan tracks to be isolated and excluding idle scanner motion and recoater movement.

## 🔍 Microstructural Characterization

The following two figures come from earlier studies of 316L–CuCrZr mixtures. They cover a wider range of compositions than the two mixtures in the acoustic dataset.

### Ferrite Distribution in Steel–Copper Mixtures

![Three-dimensional specimen views with color scales](readme-images/2.jpg)

**README Figure 2. Ferrite distribution in as-built specimens.** Reconstructed and segmented X-ray tomograms show 316L mixtures containing (a) 40, (b) 50 and (c) 60 wt.% CuCrZr. Each row has its own colour scale for ferrite volume fraction (vol.%).

*Reproduced from S. Sumarli et al., ‘Operando phase mapping in multi-material laser powder bed fusion,’ Virtual and Physical Prototyping 19 (2024), e2429132.*

### Neutron Depolarisation and Phase Evolution

![Sample layout, depolarization image and depolarization versus CuCrZr content](readme-images/3.JPG)

**README Figure 3. Neutron depolarisation across 316L–CuCrZr compositions.** From left to right, the panels show the specimen layout, the polarisation contrast neutron image and the depolarisation curve. All specimens were printed on a SISMA MySINT 100 at 200 W and 600 mm/s. The dip near 70 wt.% CuCrZr indicates a higher fraction of magnetic ferrite.

*Reproduced from A. Baganis et al., ‘Phase formation and texture evolution in 316L-CuCrZr multi-material structures fabricated by laser powder bed fusion,’ Materials & Design (2025), 114358.*

## 📊 Signal Processing and Analysis

[figures.py](Statistical%20Analysis/figures.py) plots saved features for **manuscript Figures 2–4**. The three illustrations above use separate README numbering. The script starts from precomputed arrays. It does not segment raw recordings, extract features or analyse diffraction data.

Run these commands from the repository root in a Python environment. The script takes no command-line arguments.

```sh
python -m pip install numpy pandas matplotlib "seaborn>=0.13" scipy
python "Statistical Analysis/figures.py"
```

The script reads three files from [Windowed/](Statistical%20Analysis/Windowed/). The 1,498 entries in `classspace_5000.npy` correspond to rows in both feature arrays. There are 782 records for 316L–50Cu and 716 for 316L–60Cu.

| Manuscript figure | Input and function | PNG written to [Reproduced/](Statistical%20Analysis/Reproduced/) |
|---|---|---|
| 2 · Density | `Featurespace_5000.npy` (1,498 × 26), `distributions()` | `RMS kdeplot Distribution.png` |
| 3 · Violin | `Featurespace_5000.npy` (1,498 × 26), `distributions()` | `Skewness violinplot.png` |
| 4 · Band energy | `Feature_FFT_5000.npy` (1,498 × 10), `energy()` and `dumbbell_with_delta()` | `Dumbbell_LOG10_delta.png` |

Figures 2 and 3 use the first 716 rows of each class. Figure 4 samples 716 rows per class without replacement using seed 0. Its bars show the median log energy for 60Cu minus that for 50Cu.

Each run overwrites these three PNGs and leaves [the archived plots](Statistical%20Analysis/Visualization_Plots/) unchanged. The script issues a warning about the historical labels described below.

> **Reproducibility note.** The script preserves the original plotting selections and labels for comparison. The following discrepancies need review before interpreting the plots.
>
> - **Figure 2 (RMS density).** Column 3 is the maximum plus the absolute minimum. RMS is in column 4 (zero-based indexing).
> - **Figure 3 (skewness violin).** Column 6 is sample variance. Skewness is in column 7. The archived violin distribution differs from the manuscript, so this is not an exact reproduction.
> - **Figure 4 (spectral energy).** The archived values match five 125 kHz bands from 0 to 625 kHz. The figure labels show five 150 kHz bands from 0 to 750 kHz. The original log transform adds 1e-6 to each value before taking the logarithm.

### Analysis Workflow

The diagram summarises the full study. The plotting script covers the comparison of the two mixtures using saved features.

```mermaid
%%{init: {"theme":"base","themeVariables":{"lineColor":"#000000","fontSize":"20px"},"flowchart":{"rankSpacing":32,"nodeSpacing":18,"curve":"linear"}}}%%
flowchart LR
    A["Record AE<br/>during LPBF"] --> B["Isolate scan tracks<br/>using the laser trigger"]
    B --> C["Time-domain<br/>features"]
    B --> D["Frequency-domain<br/>features"]
    C --> F["Compare the<br/>two mixtures"]
    D --> F
    F --> G["Relate AE signals<br/>to ferrite fractions<br/>from diffraction"]

    classDef level1 fill:#dbeafe,stroke:#2563eb,color:#000,font-size:20px,font-weight:bold
    classDef level2 fill:#ccfbf1,stroke:#0d9488,color:#000,font-size:20px,font-weight:bold
    classDef level3 fill:#fef3c7,stroke:#d97706,color:#000,font-size:20px,font-weight:bold
    classDef level4 fill:#ffe4e6,stroke:#e11d48,color:#000,font-size:20px,font-weight:bold
    classDef level5 fill:#ede9fe,stroke:#7c3aed,color:#000,font-size:20px,font-weight:bold
    class A level1
    class B level2
    class C,D level3
    class F level4
    class G level5
    linkStyle default stroke:#000000,stroke-width:3px
```

## 📁 Repository Structure

| Folder | Contents |
|---|---|
| [Data/](Data/) | Acoustic emission waveforms and their material labels, stored as NumPy arrays. |
| [Statistical Analysis/](Statistical%20Analysis/) | Plotting script for Figures 2–4. |
| [Windowed/](Statistical%20Analysis/Windowed/) | Saved feature arrays, normalised signals and class labels. |
| [Visualization_Plots/](Statistical%20Analysis/Visualization_Plots/) | Original plots for comparison. |
| [Reproduced/](Statistical%20Analysis/Reproduced/) | Three plots generated by the current script. |
| [readme-images/](readme-images/) | The three figures shown in this README. |

## 💡 Key Findings

The two mixtures produced distinct acoustic frequency distributions. Synchrotron diffraction confirmed a higher ferrite fraction in the mixture containing 60 wt.% CuCrZr than in the mixture containing 50 wt.% CuCrZr.

The association between these measurements suggests that structure-borne AE can indicate microstructural differences during LPBF. Quantitative prediction of phase fractions across other compositions and processing conditions would require further validation.

## 📚 Citation

If you use these data, the script or the methods, please cite the associated article.

```bibtex
@article{BaganisPandiyan_JMRT,
  title   = {Bulk Acoustic Emission Indicators of Microstructure
             Evolution During {LPBF} Processing of Steel-Copper
             Mixture Structures},
  author  = {Baganis, Antonios and Pandiyan, Vigneashwara and
             Polatidis, Efthymios and Smid, Miroslav and
             Jambor, Michal and Čapek, Jan and Sumarli, Shieren and
             Malamud, Florencia and Virágová, Eliška Šiška and
             Busi, Matteo and Lienert, Ulrich and Leinenbach, Christian},
  journal = {Journal of Materials Research and Technology},
  note    = {Accepted for publication on 14 December 2026}
}
```

## 📖 Related Publications

1. S. Sumarli et al. (2024). **Operando phase mapping in multi-material laser powder bed fusion.** *Virtual and Physical Prototyping*, 19(1), e2429132. [DOI 10.1080/17452759.2024.2429132](https://doi.org/10.1080/17452759.2024.2429132)
2. A. Baganis et al. (2025). **Phase formation and texture evolution in 316L-CuCrZr multi-material structures fabricated by laser powder bed fusion.** *Materials & Design*, 256, 114358. [DOI 10.1016/j.matdes.2025.114358](https://doi.org/10.1016/j.matdes.2025.114358)

## 🏛️ Collaborating Institutions

In Switzerland, the collaboration included Empa – Swiss Federal Laboratories for Materials Science and Technology, the Paul Scherrer Institute (PSI) and École Polytechnique Fédérale de Lausanne (EPFL). Partners in the Czech Republic included the Institute of Physics of Materials of the Czech Academy of Sciences, Brno University of Technology, Charles University and Thermo Fisher Scientific. The University of Turku (Finland), the University of Patras (Greece) and Deutsches Elektronen-Synchrotron (DESY, Germany) also participated.

## 📬 Code-related Contact

**[Vigneashwara Pandiyan](https://github.com/vigneashpandiyan)**<br>
Department of Mechanical and Materials Engineering, University of Turku, Finland<br>
[vigneashwara.solairajapandiyan@utu.fi](mailto:vigneashwara.solairajapandiyan@utu.fi)<br>
[Personal webpage](https://vigneashpandiyan.github.io/)
