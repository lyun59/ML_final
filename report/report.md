# Facial Emotion Recognition and Credit Risk Prediction

**Machine Learning Final Project Report** · June 2025, revised December 2026

Code and notebooks: [`notebooks/`](../notebooks/) · Data sources: [`data/README.md`](../data/README.md)

## Abstract

This project applies machine learning to two very different kinds of data. **Part I** compares three convolutional neural networks, trained from scratch, for facial emotion recognition on FER-2013, a seven-class dataset of 48×48 grayscale face images. ResNet18 (58.2% test accuracy) and DenseNet121 (58.0%) clearly outperform a simple two-layer CNN (49.5%), but the gap between their very low training loss and their test accuracy shows that both deep models overfit. **Part II** predicts loan default on the 32,581-row Credit Risk Dataset and compares a fully-connected deep neural network (DNN) with Logistic Regression, an RBF-kernel SVM and a Random Forest. The Random Forest performs best (ROC-AUC 0.931, accuracy 93.2%), followed by the DNN (0.916, 91.8%), and all non-linear models clearly beat Logistic Regression (0.869). Together, the two parts show where deep learning is needed (raw images) and where a classical tree ensemble remains hard to beat (structured tabular data).

## Part I: Facial Emotion Recognition on FER-2013

### 1. Motivation

As a Quantitative Finance student, I was first drawn to credit risk prediction (Part II). However, the course focuses on deep-learning architectures such as convolutional and recurrent networks, which are much better suited to images than to small tabular datasets. The main part of the project is therefore an image task, facial emotion recognition, while the credit risk study is included for completeness and as a contrast between deep learning and classical models on tabular data.

### 2. Dataset

FER-2013 [1] contains 48×48-pixel grayscale images of faces that have been automatically aligned so that each face is roughly centred and occupies a similar area. Each image is labelled with one of seven emotions. The folder version of the dataset used here [4] has 28,709 training images and 7,178 test images (Table 1).

*Table 1. Number of images per class.*

| Split | angry | disgust | fear | happy | neutral | sad | surprise | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 3,995 | 436 | 4,097 | 7,215 | 4,965 | 4,830 | 3,171 | 28,709 |
| Test | 958 | 111 | 1,024 | 1,774 | 1,233 | 1,247 | 831 | 7,178 |

The classes are clearly imbalanced: *happy* accounts for a quarter of the images, while *disgust* has only 436 training images. Always predicting *happy* would give a test accuracy of 24.7%, and random guessing among seven classes gives about 14%.

### 3. Models and Training Setup

Three architectures of increasing depth and connectivity were compared, all trained from scratch (no pre-trained weights):

- **SimpleCNN**, a lightweight LeNet-style baseline: two 3×3 convolutional layers (32 and 64 filters), each followed by ReLU and 2×2 max pooling, then a 128-unit fully connected layer and a 7-way output layer. Shallow CNNs are fast to train but have limited capacity for subtle, overlapping features such as facial expressions.
- **ResNet18** [2]: the torchvision implementation, with the first convolution changed to accept one input channel and the final layer resized to seven classes. Residual (shortcut) connections ease gradient flow and allow deeper networks to be trained reliably.
- **DenseNet121** [3]: the torchvision implementation with the same two adaptations. Each layer receives the feature maps of all preceding layers, which encourages feature reuse but usually needs more epochs to converge.

Common settings were cross-entropy loss, the Adam optimizer (learning rate 1×10⁻³) and batch size 64. Images were converted to grayscale and resized to 48×48; no augmentation was used in the main comparison. Each model got a training budget suited to its size: 5 epochs for SimpleCNN, 10 for ResNet18 and 20 for DenseNet121. The longer schedule for DenseNet121 came from a preliminary run in which all models were trained for 5 epochs (SimpleCNN 51.07%, ResNet18 55.95%, DenseNet121 53.54%) and DenseNet121 appeared to need more epochs. All models were trained on the CPU of a MacBook Air (M2); the 20 DenseNet121 epochs alone took more than six hours.

### 4. Results

#### 4.1 Overall accuracy

*Table 2. Test-set results (7,178 images). Macro-F1 is computed from the confusion matrices in Figure 2.*

| Model | Epochs | Final training loss | Test accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| SimpleCNN | 5 | 1.26 | 49.50% | 0.416 |
| ResNet18 | 10 | 0.27 | **58.23%** | 0.562 |
| DenseNet121 | 20 | 0.13 | 58.00% | **0.569** |

![Test accuracy of the three models](../figures/fer_accuracy_comparison.png)

*Figure 1. Test accuracy of the three models.*

Both deeper models outperform the SimpleCNN baseline by more than 8 percentage points. ResNet18 and DenseNet121 are practically tied: ResNet18 is marginally ahead in accuracy and DenseNet121 marginally ahead in macro-F1, even though DenseNet121 was trained for twice as many epochs.

#### 4.2 Per-class performance

![Confusion matrices of SimpleCNN, ResNet18 and DenseNet121](../figures/fer_confusion_matrices.png)

*Figure 2. Confusion matrices on the test set (rows: true class, columns: predicted class).*

*Table 3. Per-class F1 score, computed from the confusion matrices.*

| Class | SimpleCNN | ResNet18 | DenseNet121 |
|---|---:|---:|---:|
| angry | 0.36 | 0.50 | 0.49 |
| disgust | 0.07 | 0.55 | 0.56 |
| fear | 0.28 | 0.42 | 0.44 |
| happy | 0.69 | 0.78 | 0.78 |
| neutral | 0.47 | 0.53 | 0.51 |
| sad | 0.40 | 0.42 | 0.46 |
| surprise | 0.64 | 0.73 | 0.75 |

- **Easiest classes:** *happy* and *surprise* are recognized best by all three models (F1 up to 0.78 and 0.75). Their visual cues, such as a smile or an open mouth and raised eyebrows, are distinctive even in small grayscale images.
- **Hardest classes:** *fear*, *sad* and *angry* (F1 0.42 to 0.50 for the deeper models) are mostly confused with each other and with *neutral*. For example, ResNet18 labels 365 of the 1,247 *sad* faces as *neutral*.
- **Rare class:** SimpleCNN almost never predicts *disgust* (4 of 111 test images correct), whereas ResNet18 and DenseNet121 recognize about half of them (59 and 53). The deeper models cope much better with the minority class.
- **Different trade-offs:** DenseNet121 predicts *angry* more often than ResNet18. It finds more *angry*, *fear* and *surprise* faces (recall 0.59, 0.43 and 0.80, against 0.49, 0.37 and 0.75 for ResNet18) at the cost of *neutral* (recall 0.48 against 0.66).

#### 4.3 Discussion

The two deep models reach a very low training loss (0.27 and 0.13), yet their test accuracy stays around 58%. Such a large gap between training fit and test performance indicates **overfitting rather than under-training**. Training DenseNet121 for more epochs lowered its training loss further without improving test accuracy, so with 48×48 grayscale inputs and about 29k training images, extra depth and dense connectivity do not translate into better generalization. Regularization and data are the bottleneck, not model capacity.

### 5. Limitations and Future Work

- **No validation split or early stopping in the main run.** Model selection used only the final epoch. A learning-curve experiment for DenseNet121 (90/10 train/validation split, 45 epochs, horizontal-flip augmentation) was set up but had to be stopped after the first epoch because of the CPU training time.
- **Single run without fixed seeds.** Results vary between runs; SimpleCNN scored 51.07% in the preliminary run and 49.50% in the main run.
- **Compute.** CPU-only training limited the number of epochs and experiments.
- **Future work:** data augmentation (flips, small rotations and crops), class weighting or oversampling for *disgust*, ImageNet-pretrained weights, learning-rate scheduling with early stopping on a validation set, and completing the learning-curve study on a GPU.

## Part II: Credit Risk Prediction

### 1. Problem Description

Credit risk is the possibility that a borrower fails to repay a loan or meet contractual obligations, causing a loss for the lender. It is a central concern for banks and other lending institutions: reliable default prediction helps limit losses, allocate capital and comply with regulation. This part builds and compares models that estimate whether an individual loan applicant will default, simulating how a risk manager might use data-driven tools to support credit decisions.

The objectives were to:

- build a DNN using all available features;
- test whether a smaller, hand-picked feature set performs as well;
- compare the DNN with classical baselines (Logistic Regression, SVM, Random Forest);
- evaluate the models with ROC-AUC, precision and recall as well as accuracy, because the classes are imbalanced.

### 2. Dataset

The Credit Risk Dataset [5] simulates credit bureau data for 32,581 loan applications. Each record has 11 features describing the applicant (age, annual income, home ownership, employment length, length of credit history and whether they defaulted before) and the loan (intent, grade, amount, interest rate and loan amount as a fraction of income). The target `loan_status` is 1 for a default; 21.8% of the loans defaulted. Two features have missing values: `loan_int_rate` (3,116 rows, 9.6%) and `person_emp_length` (895 rows, 2.7%).

### 3. Exploratory Data Analysis

- **Class imbalance.** 78.2% of the loans were repaid and 21.8% defaulted, so a model that always predicts "no default" already reaches 78% accuracy.
- **Skewed features and implausible values.** Income is extremely right-skewed (median 55,000, maximum 6,000,000), and the data contain impossible ages (up to 144) and employment lengths (up to 123 years).
- **Defaulters** pay higher interest rates on average (13.1% against 10.4%), borrow a larger share of their income (25% against 15%) and have a lower median income (41,500 against 60,000).
- **Loan grade** is the clearest single risk indicator: the default rate rises from 10% for grade A to 98% for grade G (Table 4).
- **Loan intent.** Debt-consolidation (28.6%), medical (26.7%) and home-improvement (26.1%) loans default most often, venture (14.8%) and education (17.2%) loans least often (Figure 3).
- **Correlations with the target** (Figure 4) are strongest for `loan_percent_income` (0.38), `loan_grade` (0.37), `loan_int_rate` (0.34) and `cb_person_default_on_file` (0.18); income is negatively correlated (−0.14).

*Table 4. Number of loans and default rate per loan grade.*

| Grade | A | B | C | D | E | F | G |
|---|---:|---:|---:|---:|---:|---:|---:|
| Loans | 10,777 | 10,451 | 6,458 | 3,626 | 964 | 241 | 64 |
| Default rate | 9.96% | 16.28% | 20.73% | 59.05% | 64.42% | 70.54% | 98.44% |

![Average default rate by loan intent](../figures/credit_default_rate_by_intent.png)

*Figure 3. Average default rate by loan intent.*

![Correlation heatmap](../figures/credit_correlation_heatmap.png)

*Figure 4. Correlation heatmap. Categorical features are integer-encoded for this plot; for the nominal ones (home ownership, loan intent) the sign and size of the correlation depend on the arbitrary encoding.*

### 4. Preprocessing

1. **Train/test split:** 80% / 20%, stratified on the target (26,064 training and 6,517 test loans, both with a 21.8% default rate).
2. **Missing values:** numeric columns filled with the training-set mean, categorical columns with the training-set mode.
3. **Encoding:** one-hot encoding of the four categorical columns, giving 26 input features.
4. **Scaling:** z-score standardization fitted on the training set.

All imputation and scaling statistics are computed on the training set only, so no information from the test set leaks into training.

### 5. Models

- **Deep neural network (Keras):** `Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, sigmoid)`, trained with Adam and binary cross-entropy, batch size 256 and up to 100 epochs. 20% of the training set is held out for validation, and early stopping monitors the validation accuracy (patience 10) and restores the best weights. These settings were chosen after trying batch sizes of 64, 128 and 256 and patience values of 2, 7 and 10. The DNN was trained twice: on all 26 features, and on seven features selected from the EDA (loan grades D to G, `loan_percent_income`, `loan_int_rate` and `cb_person_default_on_file_Y`).
- **Logistic Regression** (up to 1,000 iterations), **SVM** with an RBF kernel (probabilities from Platt scaling) and a **Random Forest** with 100 trees, all from scikit-learn with otherwise default settings and all trained on the 26 features.

Seeds are fixed and the DNN is trained on the CPU with deterministic operations, so every number below is reproducible.

### 6. Results

*Table 5. Test-set results (6,517 loans). Precision, recall and F1 refer to the default class at a probability threshold of 0.5.*

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **0.932** | **0.931** | **0.963** | **0.717** | **0.822** |
| DNN (all features) | 0.918 | 0.916 | 0.910 | 0.691 | 0.785 |
| SVM (RBF kernel) | 0.911 | 0.898 | 0.902 | 0.662 | 0.764 |
| Logistic Regression | 0.868 | 0.869 | 0.769 | 0.563 | 0.650 |
| DNN (selected features) | 0.839 | 0.839 | 0.636 | 0.608 | 0.622 |

![ROC curves of all models](../figures/credit_roc_comparison.png)

*Figure 5. ROC curves of all models on the test set.*

![Learning curves of the DNN trained on all features](../figures/credit_dnn_learning_curves.png)

*Figure 6. Learning curves of the DNN trained on all features. Training stopped after 40 epochs; the weights of epoch 30, with the best validation accuracy (0.918), were restored.*

![Random Forest feature importances](../figures/credit_rf_feature_importance.png)

*Figure 7. The ten most important features of the Random Forest (mean decrease in impurity).*

### 7. Discussion

- **Non-linear models win.** The Random Forest, the DNN and the SVM all beat Logistic Regression by a wide margin (ROC-AUC 0.90 to 0.93 against 0.87). Default risk therefore depends on non-linear effects and interactions, such as the combination of income, loan-to-income ratio and home ownership, which a linear model cannot represent.
- **The Random Forest is best,** despite default settings. Trees split on thresholds, so they are largely insensitive to the skewed income distribution and the outliers that make standardized inputs harder to use for the DNN and the SVM. Its most important features are `loan_percent_income`, `person_income` and `loan_int_rate` (Figure 7).
- **The DNN is a close second.** Its learning curves (Figure 6) are smooth: after about 10 epochs the validation loss levels off while the training loss keeps falling, a mild overfitting that early stopping controls. Feature engineering (e.g., log-transformed income) and regularization could narrow the remaining gap to the Random Forest.
- **Feature selection hurt.** The seven hand-picked features lowered the DNN's ROC-AUC from 0.916 to 0.839. They were chosen from linear correlations with the target, which overlook features that matter in a non-linear way: `person_income` and renting rank second and sixth in the Random Forest importances but were not in the subset.
- **Class imbalance matters for decisions.** At the 0.5 threshold, the best model catches 72% of the defaults while 96% of its default predictions are correct. A lender who cares more about missed defaults than about rejected good customers would lower the threshold, trading precision for recall.

### 8. Conclusion and Future Work

For this tabular dataset, a Random Forest with default settings is the most accurate model, a small DNN comes close, and a linear model is clearly not enough. Using all available features matters more than the choice between a tree ensemble and a neural network. Future work includes gradient-boosted trees (XGBoost, LightGBM) with cross-validated tuning, cleaning implausible records and log-transforming skewed features, class weighting or cost-based threshold selection, probability calibration, and SHAP explanations to make individual decisions interpretable.

## Overall Conclusion

The two parts of the project show complementary sides of machine learning. On raw images (Part I), convolutional networks with residual or dense connections are clearly superior to a shallow baseline, but with limited data and compute their performance is capped by overfitting rather than by model capacity. On structured tabular data (Part II), a classical Random Forest outperforms a deep network, and the decisive factors are the features and evaluation choices rather than depth. The project gave me hands-on experience with implementing and training these models under real compute constraints, and with checking results carefully: two problems found when revising the project changed the credit-risk conclusions (see the revision notes below).

## Revision Notes

This report replaces the report submitted for the course in June 2025.

- **Part I (FER-2013)** uses the outputs of the original training run, which was not repeated. Statements that did not match the saved outputs were corrected: DenseNet121 was trained for 20 epochs, not 10, and the losses printed during training are training losses, not validation losses. Per-class metrics are now computed from the confusion matrices of that run.
- **Part II (credit risk)** was re-run after fixing two problems:
  1. The classical baselines had been trained on the seven selected features instead of all 26, because the selected-feature split overwrote the training data variables in the notebook.
  2. The DNN had been trained on an Apple GPU through the `tensorflow-metal` plugin, which made the training loss *increase* over the epochs. With the same data and seed, the DNN reaches a test ROC-AUC of about 0.83 on the GPU and about 0.92 on the CPU.

  In addition, imputation and scaling are now fitted on the training set only, and seeds are fixed. The originally reported ROC-AUCs (Logistic Regression 0.830, DNN 0.863, Random Forest 0.812, SVM 0.791) became 0.869, 0.916, 0.931 and 0.898, so the earlier conclusion that Logistic Regression was the best model no longer holds.

## References

1. I. J. Goodfellow et al., "Challenges in Representation Learning: A Report on Three Machine Learning Contests," *International Conference on Neural Information Processing (ICONIP)*, 2013.
2. K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
3. G. Huang, Z. Liu, L. van der Maaten and K. Q. Weinberger, "Densely Connected Convolutional Networks," *CVPR*, 2017.
4. M. Sambare, "FER-2013," Kaggle dataset. <https://www.kaggle.com/datasets/msambare/fer2013>
5. Lao Tse, "Credit Risk Dataset," Kaggle dataset (CC0). <https://www.kaggle.com/datasets/laotse/credit-risk-dataset>
