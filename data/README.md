# Data

| Dataset | Used in | Included here? | Source | License |
|---|---|---|---|---|
| Credit Risk Dataset (`credit_risk_dataset.csv`, 32,581 rows) | [`02_credit_risk_prediction.ipynb`](../notebooks/02_credit_risk_prediction.ipynb) | Yes | [Kaggle: laotse/credit-risk-dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) | CC0: Public Domain |
| FER-2013 (35,887 grayscale face images, 48×48) | [`01_fer2013_emotion_recognition.ipynb`](../notebooks/01_fer2013_emotion_recognition.ipynb) | No (about 140 MB) | [Kaggle: msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013) | Open Database License (ODbL) |

## Setting up FER-2013

Download the dataset from Kaggle and unzip it so that the images end up in this layout:

```
data/fer2013/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    └── (the same 7 class folders)
```

With the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (needs a Kaggle API token), run from the repository root:

```bash
kaggle datasets download -d msambare/fer2013 -p data
unzip data/fer2013.zip -d data/fer2013
```

`data/fer2013/` and `data/*.zip` are listed in `.gitignore`, so the images are never committed.

Number of images per class:

| Split | angry | disgust | fear | happy | neutral | sad | surprise | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 3,995 | 436 | 4,097 | 7,215 | 4,965 | 4,830 | 3,171 | 28,709 |
| test | 958 | 111 | 1,024 | 1,774 | 1,233 | 1,247 | 831 | 7,178 |
