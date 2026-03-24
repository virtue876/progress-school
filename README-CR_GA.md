# CR-GA: Cross-Rate Glocal Alignment for Robust Time Series Imputation

This repository contains the code for **CR-GA**, a training-time scheme to improve robustness of time-series imputation models under **missingness shift**. CR-GA keeps the backbone encoder–decoder unchanged and adds cross-missing-rate alignment during training. At deployment time, the projection head is disabled and the standard single-branch imputation path is used.

## Highlights
- **Missingness-shift robustness** via cross-rate consistency.
- **Model-agnostic**: supports multiple imputation backbones.
- **No test-time overhead**: projection head used only during training.

## Project Structure
- `train_EN.py`: main training script (baseline + CR-GA variants)
- `utils/`: data loading, models, training utilities
- `otherModel/`: backbone implementations
- `scripts/`: reproducibility scripts (added for UAI submission)
- `configs/`: YAML configs for base / same-rate / cross-rate
- `outputs/`: generated metrics/figures (created during runs)

## Environment
- Python 3.10+
- PyTorch 2.6.0
- CUDA optional (GPU recommended)

Install dependencies:
```bash
pip install -r requirements.txt
```

Optional (conda):
```bash
conda env create -f environment.yml
conda activate crga
```

Optional (Docker):
```bash
docker build -t crga .
```

## Quickstart (Minimal Reproduction)
This reproduces the **main MAE degradation figure** (Weather/ETTm2, Transformer/SAITS) with a single seed.

```bash
bash scripts/reproduce_main.sh
```

Output:
- `outputs/figs/task_degradation_2x2.png`

## Full Reproduction (All Datasets & Backbones)
This runs all datasets, all backbones, and 3 seeds. It is time-consuming.

```bash
bash scripts/reproduce_full.sh
```

Metrics will be saved under:
- `outputs/metrics/<dataset>/<model>/<variant>/...`

## Training Variants
For each backbone, we compare:
- **Base**: reconstruction only (`\lambda=0`)
- **Same-Rate**: `(r1,r2)=(0.9,0.9)`
- **Cross-Rate**: `(r1,r2)=(0.1,0.9)`

These settings are defined in `configs/<backbone>/`.

## Determinism
We enable deterministic behavior via:
- `torch.backends.cudnn.deterministic=True`
- `torch.backends.cudnn.benchmark=False`

This may slow training slightly but improves reproducibility.

## Hardware
Experiments were run on a single **NVIDIA RTX 4090 (24GB)**. Runtime varies by dataset and backbone.

## Citation
If you use this code, please cite:
```
@inproceedings{crga2026,
  title     = {CR-GA: Cross-Rate Glocal Alignment for Robust Time Series Imputation under Missingness Shift},
  author    = {Anonymous},
  booktitle = {UAI},
  year      = {2026}
}
```

---
If you need additional scripts or configs, please check `scripts/` and `configs/`.
