# ReliabilityFlow

ReliabilityFlow is a RAFT-based optical flow network with calibrated per-pixel confidence. Its GRU hidden state also feeds a confidence branch that predicts a log-variance, a confidence and a failure mask for every pixel. The confidence is trained to be the probability that the flow error is below 3 px, P(EPE < 3 px), with the binary cross-entropy.

This repository contains the model, its training code and an inference script. The trained weights are archived on Zenodo: [10.5281/zenodo.24789088](https://doi.org/10.5281/zenodo.24789088).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Paths are set through environment variables (see `rf_paths.py`); by default everything is looked up next to the code:

| Variable | Default | Contents |
|---|---|---|
| `RF_DATA` | `./data` | datasets (layout below) |
| `RF_RESULTS` | `./results` | unpack the Zenodo archive here |

Dataset layout under `RF_DATA` (only the datasets you train on are needed):

```
FlyingChairs/                      FlyingThings3D/
MPI-Sintel-complete/training/...   data_scene_flow/training/...        (KITTI 2015)
train_frame_left/spring/train/...  train_flow_FW_left/spring/train/... (Spring)
HD1K/...
```

## Weights

Download the weights archive from Zenodo and unpack it into `RF_RESULTS`. The two checkpoints are:

| File | What it is |
|---|---|
| `checkpoints/checkpoint_final.pth` | flow network after the five-stage training schedule (step 280,000), before the confidence layer is trained |
| `conf_readout/checkpoint_final_conftrained.pth` | the same network with the trained confidence layer; use this one |

## Inference

```bash
python infer.py --checkpoint $RF_RESULTS/conf_readout/checkpoint_final_conftrained.pth \
    --img1 frame1.png --img2 frame2.png --out_dir outputs/
```

It saves the flow (`flow.npy`, `flow.png`), the confidence (`confidence.npy`, `confidence.png`), a trust mask and the failure mask. Options: `--iters` (GRU iterations, default 20), `--smooth` (confidence-guided smoothing), `--rejection_tau` (confidence threshold for pixel rejection), `--device`.

## Training

1. Flow network, five-stage schedule (FlyingChairs, then FlyingThings3D, then three stages on Sintel, KITTI and mixed data with increasing corruption augmentation):

   ```bash
   python train.py --chairs_root $RF_DATA/FlyingChairs --things_root $RF_DATA/FlyingThings3D \
       --sintel_root $RF_DATA/MPI-Sintel-complete --kitti_root $RF_DATA/data_scene_flow \
       --log_dir runs/reliability_flow --ckpt_dir checkpoints/reliability_flow
   ```

   `--resume <checkpoint>` continues a run; `--eval_only --resume <checkpoint>` only evaluates; `python train.py --help` lists all options.

2. Confidence layer. Only the last confidence layer is trained, against 1[EPE < 3 px] with the binary cross-entropy; every other parameter is frozen, so the flow is unchanged:

   ```bash
   python train_conf_readout.py --cache $RF_RESULTS/conf_readout/cache.pt \
       --out $RF_RESULTS/conf_readout/checkpoint_final_conftrained.pth
   ```

   It starts from `$RF_RESULTS/checkpoints/checkpoint_final.pth` and builds a feature cache on the first run (about 8 GB).

GPU kernels are not fully deterministic; re-running gives small numerical differences.

## Licences

- Code: MIT (`LICENSE`).
- Weights (Zenodo): CC BY-NC 4.0, because the models are trained on KITTI 2015 and other datasets restricted to non-commercial research use.
- Datasets are not redistributed; obtain them from their authors under their own licences.

## Citation

```
[BibTeX entry to be added on publication]
```
