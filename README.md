# Brain Tumor MRI Classification with EfficientNetB0

A research notebook for three-class classification of contrast-enhanced brain MRI slices into **meningioma, glioma, and pituitary tumor**.

The implementation uses ImageNet-pretrained EfficientNetB0, patient-balanced slice weights, sparse focal loss, validation-only class-logit calibration, and five-fold patient-disjoint evaluation. It also generates evaluation plots and Grad-CAM visual explanations.

> **Research use only.** This project is an academic prototype, not a medical device. It must not be used to diagnose patients or guide treatment.

## Repository contents

```text
brain-tumor-mri-classification/
├── brain_tumor_efficientnetb0_patient_balanced_focal_calibrated_cv5.ipynb
└── README.md
```

## Run the project (Google Colab)

This notebook is designed to run in **Google Colab with a T4 GPU**. A local CPU-only setup is not recommended for the full five-fold training run.

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and upload the `.ipynb` file from this repository.
3. Select **Runtime → Change runtime type → T4 GPU** (or another compatible GPU).
4. Run the notebook from top to bottom using **Runtime → Run all**.
5. Authorize Google Drive access when prompted. The notebook stores its dataset cache, checkpoints, and fold-resume state in Google Drive.
6. Allow the notebook to download and verify the public Figshare dataset if no compatible cache is already available.
7. Wait for all five folds and the evaluation/visualization cells to finish. The final cells print the research-run summary and metrics.

### Dataset

The notebook uses the publicly available Figshare brain-tumor MRI dataset (version 5):

- Dataset/API record: https://doi.org/10.6084/m9.figshare.1512427
- Expected data: 3,064 contrast-enhanced MRI slices from 233 patients.
- Classes: meningioma, glioma, and pituitary tumor.

The notebook downloads the four source archives automatically and checks their expected file sizes and MD5 hashes before extraction. You do not need to download the dataset manually.

### Environment and dependencies

Use a fresh Colab GPU runtime with TensorFlow **2.16 or newer**. The notebook checks for the required Colab libraries, including:

- TensorFlow / Keras
- NumPy, pandas, SciPy
- scikit-learn
- OpenCV (`cv2`), h5py
- Matplotlib and Seaborn
- Requests and Pillow

The notebook intentionally does not downgrade TensorFlow or install pinned package versions. If the environment check fails, reconnect to a fresh Colab T4 runtime and run the notebook again.

## Method overview

1. Decode the original `.mat` files and read patient IDs.
2. Apply per-image robust intensity scaling and resize slices to 224 × 224.
3. Create five stratified, patient-disjoint outer folds and patient-disjoint validation subsets.
4. Train EfficientNetB0 using patient/class-balanced slice weights and sparse focal loss.
5. Fine-tune the later EfficientNet blocks with a warm-up and cosine learning-rate schedule.
6. Estimate class-logit adjustment using validation data only; do not tune on outer-test labels.
7. Pool once-only out-of-fold predictions and report slice-level and patient-level metrics.
8. Generate confusion matrices, ROC curves, prediction examples, and Grad-CAM visualizations.

## Checkpoints and resuming

The notebook mounts Google Drive and creates this project directory:

```text
MyDrive/
└── brain_tumor_efficientnet_simple/
    ├── data/
    ├── cache/
    └── focused_fix_cv5_state_v1/
```

Completed fold state and model weights are saved to Drive. If Colab disconnects, reconnect to a T4 GPU, open the same notebook, authorize Drive, and run all cells again. Completed folds with matching experiment settings and test indices can be reused rather than retrained.

Keep the experiment tag and fold configuration unchanged when resuming an existing run. Set `FORCE_RETRAIN = True` only if you intentionally want to retrain and replace the saved run.

## Optional MRI upload demonstration

The notebook includes an optional image-upload demo controlled by `RUN_UPLOAD_DEMO` near the end. It is disabled by default so that **Run all** does not pause for an upload prompt. The demonstration is for academic visualization only, not diagnosis.

## Reported research results

The accompanying manuscript reports the following pooled out-of-fold slice-level results for the calibrated model:

| Metric | Reported result |
|---|---:|
| Accuracy | 89.16% |
| Macro-F1 | 87.48% |
| Macro one-vs-rest AUC | 97.15% |
| Meningioma recall | 75.14% |

The manuscript also reports patient-level accuracy of 89.27% and patient-level meningioma recall of 86.59%. Results can vary if the experiment, data, software, or training environment changes. The uploaded notebook is the executable implementation; run it to generate the outputs for your own execution.
