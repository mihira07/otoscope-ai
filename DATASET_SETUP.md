# AI Otoscope dataset and CNN + ViT training

## Dataset source

Download the public five-class Otoscopic Image Dataset:
https://www.kaggle.com/datasets/ucimachinelearning/otoscopic-image-dataset

The published collection contains about 3,000 images across the same five labels used by this project:
- Acute Otitis Media
- Cerumen Impaction
- Chronic Otitis Media
- Myringosclerosis
- Normal

This is not 5,000 independent clinical images. Do not count rotations, flips, or colour-augmented copies as new patients or independent source images. The training pipeline uses online augmentation on training images only and keeps source-photo groups separated between train/validation/test.

## Put the images here

Extract the Kaggle download and arrange folders exactly like this (folder spelling matters):

```
otoscope-ai/
  datasets/
    Otoscopic_Data/
      Acute Otitis Media/
        image001.jpg
      Cerumen Impaction/
        image001.jpg
      Chronic Otitis Media/
        image001.jpg
      Myringosclerosis/
        image001.jpg
      Normal/
        image001.jpg
```

Images may be JPG, JPEG, PNG, or BMP. If the downloaded archive has different folder names, rename the five class folders to the names above. Do not move an image to a different class to balance counts.

## Recommended Windows environment

Use Python 3.11 (64-bit) for the deep-learning training environment. Python 3.14 may not have compatible PyTorch / Torchvision wheels for every release.

From `C:\otoscope-ai`:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python -m pip install torch torchvision onnx onnxruntime
```

If `py -3.11` is not found, install Python 3.11 64-bit first. For a CUDA-enabled PyTorch build, use the official PyTorch install selector for the Windows / Pip / CUDA combination supported by your NVIDIA driver.

## Train both models

With the virtual environment active:

```
cd backend
python ml\train_deep.py --data ..\datasets\Otoscopic_Data --epochs 12 --batch 4 --samples-per-epoch 5000 --models cnn vit
```

- CNN = ResNet-50 transfer learning.
- ViT = Vision Transformer ViT-B/16 transfer learning.
- Both models are trained and evaluated independently.
- A soft-voting ensemble is evaluated on the same untouched held-out test groups.
- Outputs are saved in `backend\models\model_cnn.onnx`, `model_vit.onnx`, and `metrics_deep.json`.

The default is 5,000 augmented training presentations per epoch, sampled with replacement from the training partition. These are not 5,000 independent source photographs. If the GPU runs out of memory, lower the batch size to 2. Training downloads ImageNet-pretrained weights on the first run, so internet access is required.

## Important evaluation limits

The 80% threshold is a reporting/abstention threshold, not a guarantee of 80% accuracy and not a calibrated medical probability. The public dataset's patient identifiers and clinical annotation process are not fully documented. Do not use the model for medical diagnosis or treatment decisions. Independent clinical validation is required.
