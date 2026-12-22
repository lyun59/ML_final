# Facial Emotion Recognition & Credit Risk Prediction

Final project for a machine-learning course (Spring 2025). It applies machine learning to two very different kinds of data:

1. **Facial emotion recognition (FER-2013):** a simple CNN, ResNet18 and DenseNet121 are trained from scratch in PyTorch to classify 48×48 grayscale face images into seven emotions.
2. **Credit risk prediction:** a Keras deep neural network is compared with Logistic Regression, an SVM and a Random Forest for predicting loan default from tabular data.

**Full report:** [report/report.md](report/report.md) ([PDF](report/report.pdf))

## Results

### Part 1: Facial emotion recognition (FER-2013)

| Model | Epochs | Test accuracy | Macro-F1 |
|---|---:|---:|---:|
| SimpleCNN | 5 | 49.50% | 0.416 |
| ResNet18 | 10 | **58.23%** | 0.562 |
| DenseNet121 | 20 | 58.00% | **0.569** |

![Confusion matrices of SimpleCNN, ResNet18 and DenseNet121](figures/fer_confusion_matrices.png)

- ResNet18 and DenseNet121 beat the SimpleCNN baseline by more than 8 percentage points and are practically tied with each other. For reference, chance level is 14% and always predicting *happy* gives 24.7%.
- *Happy* and *surprise* are the easiest emotions. *Fear*, *sad* and *angry* are often confused with each other and with *neutral*.
- Both deep models reach a very low training loss but only about 58% test accuracy. They overfit, so regularization and augmentation matter more than extra depth.

### Part 2: Credit risk prediction

| Model | Accuracy | ROC-AUC | Recall (default class) |
|---|---:|---:|---:|
| **Random Forest** | **0.932** | **0.931** | **0.717** |
| DNN (all 26 features) | 0.918 | 0.916 | 0.691 |
| SVM (RBF kernel) | 0.911 | 0.898 | 0.662 |
| Logistic Regression | 0.868 | 0.869 | 0.563 |
| DNN (7 selected features) | 0.839 | 0.839 | 0.608 |

<img src="figures/credit_roc_comparison.png" width="560" alt="ROC curves of all credit-risk models">

- The Random Forest performs best and the DNN is a close second. All non-linear models clearly beat Logistic Regression.
- All 26 features work better than a hand-picked subset of 7 (ROC-AUC 0.916 vs. 0.839).
- Only 22% of the loans default. At a 0.5 threshold the best model catches 72% of the defaults, so in practice the threshold should be tuned to the cost of a missed default.

## Repository structure

```
ML_final/
├── notebooks/
│   ├── 01_fer2013_emotion_recognition.ipynb   # Part 1 (PyTorch)
│   └── 02_credit_risk_prediction.ipynb        # Part 2 (Keras, scikit-learn)
├── data/
│   ├── README.md                              # dataset sources, licenses, FER-2013 download
│   └── credit_risk_dataset.csv
├── figures/                                   # figures used in this README and the report
├── report/
│   ├── report.md                              # full write-up
│   └── report.pdf
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/lyun59/ML_final.git
cd ML_final
pip install -r requirements.txt   # Python 3.10 or newer, ideally in a virtual environment
jupyter lab
```

- **Credit risk notebook:** runs in about 1.5 minutes on a laptop CPU. The results are reproducible: seeds are fixed and the DNN is trained on the CPU with deterministic operations.
- **FER-2013 notebook:** first download the images into `data/fer2013/` (see [data/README.md](data/README.md)). Training all three models from scratch takes hours on a CPU; DenseNet121 alone took more than 6 hours on a MacBook Air (M2). The notebook uses a CUDA or Apple-Silicon (MPS) GPU when one is available. Its saved outputs are from the original training run.

## Notes

- **Apple-Silicon GPUs and Keras:** the credit-risk DNN is deliberately trained on the CPU. With the `tensorflow-metal` plugin (1.2.0, TensorFlow 2.16), its training loss *increased* over the epochs and the test ROC-AUC fell from about 0.92 to about 0.83.
- **Revision (December 2026):** after the course submission, the credit-risk part was corrected and re-run. The classical baselines had been trained on the 7-feature subset, and the DNN on the faulty GPU plugin. See the [revision notes](report/report.md#revision-notes) in the report.

## License

This project is released under the [MIT License](LICENSE). The datasets are not covered by it and keep their own licenses (see [data/README.md](data/README.md)).
