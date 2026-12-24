# Deepfake Face Detection

Binary classification of real vs AI-generated face images, comparing three architectures and a fine-tuning improvement experiment.

**Dataset:** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (Kaggle)
**Stack:** PyTorch, torchvision, scikit-learn, Streamlit

---

## Results

Trained on 12,000 images, validated on 2,000, evaluated on 2,000 held-out images. Labels: `fake = 0`, `real = 1`.

| Model | Test accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | ROC-AUC |
|---|---|---|---|---|---|
| NN (MLP) | 70.00% | 68.94% | 72.80% | 70.82% | 77.06% |
| CNN (3 blocks) | 81.30% | 82.95% | 78.80% | 80.82% | 89.33% |
| ResNet18 baseline | 84.95% | 91.26% | 77.30% | 83.70% | 94.46% |
| ResNet18 improved | 93.95% | 94.53% | 93.30% | 93.91% | 98.56% |

**ResNet18 baseline** = pretrained backbone with `layer4` fine-tuned (86.50% validation).
**ResNet18 improved** = `layer3` + `layer4` + head trained with AdamW, discriminative learning rates, conservative augmentation, mixed precision and early stopping, starting from the baseline weights (94.75% validation).

Improvement over the baseline: **+9.0 accuracy points**.

These are the results of the run saved in the notebook. Training is stochastic (augmentation, weight initialisation, early stopping), so a fresh run can differ by about one accuracy point.

---

## Repository layout

```
deepfake_face_detection.ipynb   training notebook (self-contained, downloads the data)
app.py                          Streamlit inference app
requirements.txt
models/                         put the exported .pth files here (not committed)
```

## Run the notebook

1. Open `deepfake_face_detection.ipynb` in Google Colab.
2. `Runtime > Change runtime type > T4 GPU`.
3. `Runtime > Run all`.

The notebook downloads the dataset with KaggleHub, so no manual upload is needed. The first run downloads about 600 MB.

Training takes roughly 25 to 35 minutes on a T4. Checkpoints and plots are written to `/content/deepfake_outputs/`, and the last cells export a ZIP for the app.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app needs the exported checkpoints in `models/`:

```
models/
  nn_best.pth
  cnn_best.pth
  resnet18_best.pth      # the improved ResNet18
```

`resnet18_best.pth` is produced by the export cell in the notebook (it is a copy of `resnet18_improved.pth` under the filename the app expects). `test_metrics.csv` from the same export feeds the metrics tab.

## Limitations

- Only 12,000 of the 100,000 available training images are used.
- Every fake image in this dataset comes from the same generator family (StyleGAN), so part of the accuracy reflects that generator fingerprint. Accuracy on fakes from a different generator is expected to be lower.
- Scores are uncalibrated, and the model does not verify that the input actually contains a face.
