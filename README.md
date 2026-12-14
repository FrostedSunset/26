# MultiscaleUQ

Cervical cell image detection code organized based on the DEIM (DETR with Improved Matching) framework, customized for cell detection (6 classes: NILM / ASC-US / LSIL / ASC-H / HSIL / SCC) for the RT-DETR / D-FINE family.

This directory is a minimal executable version without ablation experiment variants, duplicated code, custom operator compilation modules (compile_module/), and additional code for distillation/export/visualization have been removed. Only the training, validation, and inference pipeline of the main model is retained.

## Directory Structure

```
MultiscaleUQ/
├── train.py                 # Training / validation entry point
├── requirements.txt         # Runtime dependencies
├── configs/
│   ├── deim/deim_hgnetv2_n_custom.yml   # Main model config (entry)
│   ├── dfine/dfine_hgnetv2_n_custom.yml # Model architecture (backbone/encoder/decoder)
│   ├── dataset/custom_detection.yml     # Dataset paths / number of classes
│   ├── base/                # Base configs for data augmentation, optimizer, scheduler, loss, etc.
│   └── runtime.yml          # Training runtime config
├── engine/                  # Framework core code
│   ├── core/                # Config parsing, registration mechanism
│   ├── backbone/            # HGNetv2 backbone network
│   ├── deim/                # DEIM detection head, DFINE decoder, matching/loss/post-processing
│   ├── data/                # COCO dataset, data augmentation, evaluation
│   ├── solver/              # Training / validation engine
│   ├── optim/  misc/  logger_module/
│   └── extre_module/        # Training utilities (EMA attention, FLOPs statistics, COCO evaluation tools, etc.)
├── tools/inference/         # PyTorch inference scripts
└── weight/hgnetv2/          # HGNetv2-B0 pretrained weights
```

## Environment

- Python 3.12, GPU requires CUDA 12.8+ 
- PyTorch installation
  ```bash
  pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
  ```
- Other dependencies:`pip install -r requirements.txt`

## Data

COCO-format cervical cell dataset (coco_dataset(2)): train 2400 / val 240 / test 240, approximately 55k bounding box annotations, 6 classes. Paths are configured in configs/dataset/custom_detection.yml.

## Usage

```bash
# Training (from scratch)
python train.py -c configs/deim/deim_hgnetv2_n_custom.yml

# Validation only (load an existing checkpoint)
python train.py -c configs/deim/deim_hgnetv2_n_custom.yml --test-only -r <checkpoint.pth>

# Single image / video inference
python tools/inference/torch_inf.py -c configs/deim/deim_hgnetv2_n_custom.yml -r <checkpoint.pth> -i <image_or_video> -o inference_results/exp
```

Training outputs (checkpoints, logs) are written to outputs/deim_hgnetv2_n_custom/ by default.

## Experimental Results

The cleaned source code has completed a 10-epoch validation training test on coco_dataset(2) (pretrained backbone + 640×640):

Best validation AP 0.293 / AP50 0.479 (epoch 3)
Trained checkpoint: checkpoints/best_stg1.pth

```bash
# Load checkpoint for validation only
python train.py -c configs/deim/deim_hgnetv2_n_custom.yml --test-only -r checkpoints/best_stg1.pth
```
