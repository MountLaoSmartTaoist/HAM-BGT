# HAM-BGT: Harmonic-Aware Multimodal Brain Graph Transformer

Official PyTorch implementation of **"HAM-BGT: Harmonic-Aware Multimodal Brain Graph Transformer for Brain Disease Diagnosis"** (MICCAI 2026).

<p align="center">
  <img src="pipeline.png" width="95%"/>
</p>

## Highlights

- **Connectome-harmonic perspective**: The first framework to explicitly model multimodal brain networks via connectome harmonics, capturing how structural wiring constrains functional coordination.
- **Spectral Graph Filtering-Based Harmonic Encoding (SGFBHE)**: Injects structural topological priors into functional connectivity representations through radial basis spectral filters.
- **Harmonic-Aware Filter**: Enforces connectome-harmonic constraints during Transformer message passing, adaptively reorganizing regional features across frequency bands.
- **State-of-the-art performance** on ABIDE (ASD vs. NC) and ADNI (AD vs. NC, AD vs. MCI, MCI vs. NC) benchmarks.

## Framework Overview

HAM-BGT comprises three synergistic components:

1. **Harmonic-Aware Multimodal Regional Features Extraction** — Computes harmonic encoding from structural connectivity eigendecomposition, then concatenates it with functional connectivity to form multimodal node features.
2. **Harmonic-Aware Multimodal Brain Graph Encoder** — Stacks *L* layers of multimodal brain graph Transformer (multi-head self-attention) followed by a Harmonic-Aware Filter that applies adaptive spectral filtering in the connectome-harmonic domain.
3. **Graph-Level Readout** — Aggregates node embeddings via Orthonormal Clustering Readout (OCREAD) for downstream classification.

## Installation

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 1.12
- CUDA ≥ 11.3 (recommended)

### Setup

```bash
git clone https://github.com/<your-username>/HAM-BGT.git
cd HAM-BGT

# Create conda environment (recommended)
conda create -n hambgt python=3.10 -y
conda activate hambgt

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch Geometric
pip install torch-geometric

# Install other dependencies
pip install numpy scipy scikit-learn nilearn pandas tqdm tensorboard
```

## Data Preparation

### Datasets

We evaluate on two public datasets:

| Dataset | Task | Subjects | Description |
|---------|------|----------|-------------|
| [ADNI](http://adni.loni.usc.edu/) | AD vs. NC | 294 | Alzheimer's Disease vs. Normal Controls |
| [ADNI](http://adni.loni.usc.edu/) | AD vs. MCI | 268 | Alzheimer's Disease vs. Mild Cognitive Impairment |
| [ADNI](http://adni.loni.usc.edu/) | MCI vs. NC | 374 | Mild Cognitive Impairment vs. Normal Controls |
| [ABIDE](http://fcon_1000.projects.nitrc.org/indi/abide/) | ASD vs. NC | 95 | Autism Spectrum Disorder vs. Normal Controls |

### Data Format

Organize your data as follows. The brain is parcellated into 90 ROIs (AAL atlas) or 116 ROIs (for ABIDE).

```
data/
├── ADNI/
│   ├── FC/           # Functional connectivity matrices (.mat or .npy), shape [N, N]
│   ├── SC/           # Structural connectivity matrices (.mat or .npy), shape [N, N]
│   └── labels.csv    # Subject labels
└── ABIDE/
    ├── FC/
    ├── SC/
    └── labels.csv
```

- **Functional connectivity (FC)**: Pearson correlation of BOLD time series between ROIs, computed from fMRI data (preprocessed with [DPARSF](http://rfmri.org/DPARSF)).
- **Structural connectivity (SC)**: Fiber counts between ROIs from deterministic tractography on DTI data (processed with [PANDA](https://www.nitrc.org/projects/panda/)).

### Preprocessing

On the first run, the code will automatically compute and cache eigendecomposition and harmonic encodings:

```
dataset/
└── k{num_eigenvectors}/
    └── {task}_{SC_mode}/
        ├── FC.npy
        ├── SC.npy
        ├── labels.npy
        ├── eigenvalues.npy
        ├── eigenvectors.npy
        └── HE.npy
```

## Usage

### Training

```bash
# ADNI: AD vs. NC
python main.py --data AD_NC --path /path/to/ADNI/ --device cuda:0

# ADNI: AD vs. MCI
python main.py --data AD_MCI --path /path/to/ADNI/ --device cuda:0

# ADNI: MCI vs. NC
python main.py --data MCI_NC --path /path/to/ADNI/ --device cuda:0

# ABIDE: ASD vs. NC
python main.py --data ASD_NC --path /path/to/ABIDE/ --device cuda:0
```

### Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | `ASD_NC` | Task: `AD_NC`, `AD_MCI`, `MCI_NC`, `ASD_NC` |
| `--path` | — | Path to dataset directory |
| `--num_eigenvectors` | `10` | Number of eigenvectors *k* for harmonic encoding |
| `--layers` | `3` | Number of encoder layers *L* |
| `--SC_mode` | `original` | SC preprocessing: `original`, `binary`, `normalized` |
| `--lr` | `1e-4` | Learning rate |
| `--epoch_num` | `1000` | Max training epochs |
| `--patience` | `600` | Early stopping patience |
| `--batch_size` | `64` | Batch size |
| `--dropout` | `0.5` | Dropout rate |
| `--K` | `5` | Number of cross-validation folds |
| `--frequency_cutoff` | `None` | Spectral cutoff (auto-computed if `None`) |
| `--cluster_num` | `4` | Number of readout clusters |

### Monitoring

Training logs are saved to `log/` and TensorBoard events to `runs/`:

```bash
tensorboard --logdir runs/
```

## Project Structure

```
HAM-BGT/
├── main.py                        # Training entry point
├── models/
│   ├── BTN.py                     # HAM-BGT model definition
│   ├── HAFilter.py                # Harmonic-Aware Filter (spectral filtering)
│   └── cluster_pooling.py         # OCREAD graph-level readout
├── dataset/
│   ├── data_process.py            # Data loading & harmonic encoding computation
│   ├── data_utils.py              # Eigendecomposition utilities
│   ├── dataset.py                 # PyTorch Dataset class
│   ├── get_orig_data.py           # Raw data loading (ADNI / ABIDE)
├── utils/
│   ├── arg.py                     # Argument parser
│   ├── train_eval.py              # Training and evaluation logic
│   ├── log_utils.py               # Logging utilities
│   ├── seed_utils.py              # Random seed utilities
│   ├── checkpoint_utils.py        # Model checkpointing
│   └── tensorboard_utils.py       # TensorBoard helpers
└── README.md
```
Note: This paper has been conditionally accepted by MICCAI 2026. The current release contains the core model code only. The complete codebase (including data preprocessing scripts, evaluation pipelines, and pretrained weights) will be made available upon final acceptance.
## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{hambgt2026,
  title     = {HAM-BGT: Harmonic-Aware Multimodal Brain Graph Transformer for Brain Disease Diagnosis},
  author    = {Anonymous},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  year      = {2026}
}
```

## Acknowledgements

This work uses publicly available datasets [ADNI](http://adni.loni.usc.edu/) and [ABIDE](http://fcon_1000.projects.nitrc.org/indi/abide/). We thank the contributors of [BrainNetTF](https://github.com/Wayfear/BrainNetworkTransformer), [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), and [SchNet](https://github.com/atomistic-machine-learning/schnetpack) for their open-source implementations.

## License

This project is released under the [MIT License](LICENSE).
