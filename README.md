# Patch U-Net for cell segmentation in urine microscopy

**Amirparsa Barghamadi · Special Topics I · Individual course project**  
Islamic Azad University, South Tehran Branch

Can a patch-based U-Net segment urinary cells on a CPU at reduced resolution? This notebook partially reimplements the segmentation approach of [Liou et al., Scientific Data 11, 155 (2024)](https://doi.org/10.1038/s41597-024-02975-0). It predicts **cell vs. background**, not cell types or a UTI diagnosis. For coursework only.

## Experiment

- Resize to 30% of original height and width. Sample 256 × 256 patches with up to 20 attempts to include foreground during training. Apply random horizontal and vertical flips.
- Train a TensorFlow/Keras U-Net with batch and instance normalization, BCE + Dice loss, Adam (0.001), batch size 1 and up to 40 epochs. Choose weights by soft Dice on random validation patches.
- Merge overlapping predictions by pixelwise maximum (64 px overlap), resize to the original dimensions and threshold at 0.5.

## Run locally

Suggested environment: Python 3.10, x86-64 CPU. TensorFlow 2.10.1 matches the original run; other dependency pins are suggested, not a verified environment lock.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_tiles.py
python -m notebook patch_unet.ipynb
```

Obtain data via the paper's Data Records section and follow its terms. No images, masks or weights are distributed. Prepare disjoint splits locally, preserving the published split where available. Each split needs matching filenames:

```text
data/{train,validation,test}/img/example.tif
data/{train,validation,test}/bin_mask/example.tif
```

Use consistent channel counts, 16-bit intensity scaling (division by 65535), and single-channel masks with positive foreground. Check the source intensity range before training. Each scaled dimension must be at least 256 pixels. Run cells in order from the repository root. Checkpoints and logs go to `runs/`.

## Results and limitations

The original course notebook reported mean per-image Dice 0.522457, IoU 0.401743, precision 0.798285 and recall 0.440734, with pooled pixel ROC-AUC 0.638696. Recall was substantially lower than precision.

**Historical values only.** The original tiling loop could skip bottom and right borders for non-aligned dimensions. This edition covers those borders and isolates checkpoints by run. Metrics have not been recomputed after the fix. `test_tiles.py` checks spatial coverage with a mock predictor, not model accuracy. Only one scale was explored; random validation crops can add noise to checkpoint selection. No claim of matching the paper's results.
