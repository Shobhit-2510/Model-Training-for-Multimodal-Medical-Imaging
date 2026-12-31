<div align="center">

![Model Training for Multimodal Medical Imaging](assets/banner.svg)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-PEFT%20%7C%20TRL-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![JAX](https://img.shields.io/badge/JAX-Flax%20%7C%20Optax-00A67E?style=flat-square) ![Models](https://img.shields.io/badge/Models-MedGemma%20%7C%20PaliGemma-FFD21E?style=flat-square&logo=huggingface&logoColor=black)

</div>

## Overview

This repository contains training, evaluation, and inference pipelines for multimodal vision-language models applied to medical imaging datasets. It spans two complementary tracks:

1. **MedGemma Pipeline (`Project_Sem5/`)**: A PyTorch (CUDA 12.1) fine-tuning, evaluation, and prediction workflow built with Hugging Face `transformers`, `peft`, `trl`, and `evaluate`.
2. **PaliGemma Bone Marrow Pipeline (`Summer_Project_2025/`)**: A JAX / Flax / Optax training and evaluation workflow using `paligemma_tokenizer.model` (`sentencepiece`) and structured `bone_marrow_*.jsonl` splits, accompanied by JSON training and validation loss logs.

## Key Engineering Highlights

- **Dual-Framework VLM Workflows**: Supports both **PyTorch / PEFT / TRL** (`Project_Sem5/`) for MedGemma fine-tuning and **JAX / Flax / Optax / Orbax** (`Summer_Project_2025/`) for PaliGemma training.
- **Structured Dataset Splits**: Preprocessed bone marrow multimodal datasets stored in JSONL format (`bone_marrow_train*.jsonl`, `bone_marrow_valid*.jsonl`, `bone_marrow_test*.jsonl`) with dedicated preprocessing (`Data_Pre_processing.ipynb`).
- **Experiment & Loss Tracking**: Recorded training and validation loss logs in `Summer_Project_2025/Loss_Log/` across learning rates (`5e-6` and `5e-5`, batch size `16`, sequence length `1400`) alongside TensorBoard (`2.19`) support.
- **Reproducible Environments**: Conda environment specification (`Project_Sem5/medgemma.yml`) and pinned dependency manifests (`requirements.txt`, `conda_packages.txt`) for both project tracks, plus full documentation in `Conference_Paper.pdf` and `Project Report.pdf`.

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Medical Imaging Data"] --> B["Data Preprocessing (Data_Pre_processing.ipynb)"]
    B --> C["JSONL Splits (train / valid / test)"]
    C --> D["PaliGemma Pipeline (JAX / Flax / Optax)"]
    C --> E["MedGemma Pipeline (PyTorch / PEFT / TRL)"]
    D --> F["Loss Logging and Checkpoints (Loss_Log / Orbax)"]
    E --> G["Evaluation and Prediction (Evaluation.ipynb / Prediction.ipynb)"]
    F --> H["Model Artifacts on Hugging Face"]
    G --> H
```

## Repository Structure

| Path | Description |
| :--- | :--- |
| `assets/banner.svg` | Repository header banner SVG |
| `Project_Sem5/Training.ipynb` | MedGemma fine-tuning notebook |
| `Project_Sem5/Evaluation.ipynb` | Model evaluation notebook |
| `Project_Sem5/Prediction.ipynb` | Inference and prediction notebook |
| `Project_Sem5/medgemma.yml` | Conda environment definition (`medgemma`, Python >= 3.10, CUDA 12.1) |
| `Project_Sem5/requirements.txt` | Pinned Python dependencies for `Project_Sem5` |
| `Project_Sem5/conda_packages.txt` | Conda package export for `Project_Sem5` |
| `Summer_Project_2025/Data_Pre_processing.ipynb` | Bone marrow dataset preprocessing notebook |
| `Summer_Project_2025/Training.ipynb` | PaliGemma JAX/Flax training notebook |
| `Summer_Project_2025/Evaluation_old_model.ipynb` | Evaluation notebook for baseline model |
| `Summer_Project_2025/Evaluation_new_model*.zip` | Archived evaluation outputs for trained models |
| `Summer_Project_2025/bone_marrow_*.jsonl` | Train, validation, and test JSONL dataset splits |
| `Summer_Project_2025/paligemma_tokenizer.model` | SentencePiece tokenizer model for PaliGemma |
| `Summer_Project_2025/Loss_Log/` | JSON train/val loss logs (`bs_16`, `seqlen_1400`, `lr_000005` / `lr_00005`) |
| `Summer_Project_2025/requirements.txt` | Pinned Python dependencies for `Summer_Project_2025` |
| `Summer_Project_2025/conda_packages.txt` | Conda package export for `Summer_Project_2025` |
| `Conference_Paper.pdf` | Conference paper documenting methodology and findings |
| `Project Report.pdf` | Comprehensive project report |

## Verified Tech Stack

- **MedGemma Track (`Project_Sem5/`)**: Python `>=3.10`, PyTorch + TorchVision (`cu121`), `transformers==4.56`, `peft==0.17`, `trl==0.23`, `datasets==4.0.0`, `evaluate==0.4.6`, `accelerate`, `tensorboard==2.19`, `numpy`, `jupyter`
- **PaliGemma Track (`Summer_Project_2025/`)**: `jax==0.5.3` (`jax-cuda12-pjrt`, `jaxlib`), `flax==0.10.5`, `optax==0.2.5`, `orbax-checkpoint==0.11.16`, `chex==0.1.89`, `einops==0.8.1`, `tensorflow==2.19.0`, `keras==3.10.0`, `sentencepiece==0.2.0`, `scikit-learn`, `scipy`, `pandas==2.3.1`, `matplotlib==3.10.3`, `seaborn==0.13.2`, `tensorboard==2.19.0`, `h5py==3.14.0`, `pillow`, `kagglehub==0.3.12`, `tqdm==4.67.1`

## Setup & Run

### Option 1: MedGemma Pipeline (`Project_Sem5`)

```bash
gh repo clone Shobhit-2510/Model-Training-for-Multimodal-Medical-Imaging
cd Model-Training-for-Multimodal-Medical-Imaging/Project_Sem5

conda env create -f medgemma.yml
conda activate medgemma

jupyter notebook
```

Run the notebooks in order: `Training.ipynb` -> `Evaluation.ipynb` -> `Prediction.ipynb`.

### Option 2: PaliGemma Pipeline (`Summer_Project_2025`)

```bash
cd Model-Training-for-Multimodal-Medical-Imaging/Summer_Project_2025

pip install -r requirements.txt
jupyter notebook
```

Run `Data_Pre_processing.ipynb` -> `Training.ipynb` -> `Evaluation_old_model.ipynb`.

## Pretrained & Fine-Tuned Models

Trained checkpoints and model artifacts are hosted on Hugging Face: [sshobhit1106/Project_2025](https://huggingface.co/sshobhit1106/Project_2025/tree/main)
