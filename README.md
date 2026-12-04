# Depression Detection in Reddit Posts

A binary text-classification project that flags Reddit posts showing signs of depression. It compares classic TF-IDF machine-learning baselines with a deep-learning model that puts a convolutional (CNN) head on top of RoBERTa embeddings.

Built as part of my Data Science master's coursework (Deep Learning).

## Results

| Model | Accuracy | Precision (depressed) | Recall (depressed) | F1 (depressed) |
|---|---|---|---|---|
| TF-IDF + KNN | 53% | 0.93 | 0.06 | 0.11 |
| TF-IDF + Logistic Regression | 95% | 0.98 | 0.92 | 0.95 |
| TF-IDF + XGBoost | 95% | 0.98 | 0.93 | 0.95 |
| TF-IDF + SVM | 96% | 0.98 | 0.93 | 0.95 |
| RoBERTa + CNN (10 epochs) | 94% | 0.99 | 0.90 | 0.94 |
| RoBERTa + CNN (15 epochs) | 95% | 0.98 | 0.92 | 0.95 |
| **RoBERTa + CNN (20 epochs)** | **96%** | **0.98** | **0.94** | **0.96** |

Key takeaways:
- Well-tuned linear models on TF-IDF features are a strong baseline on this dataset; KNN fails because sparse, high-dimensional TF-IDF vectors make distance-based neighbours unreliable.
- The RoBERTa + CNN model improves steadily with more training and reaches the best recall on the depressed class (0.94), which matters most for a screening use case where missed cases are costly.

## Dataset

`depression_dataset_reddit_cleaned.csv` — about 7,700 cleaned Reddit posts labelled `1` (depressed) or `0` (not depressed), with roughly balanced classes. The dataset is publicly available on Kaggle ("Depression: Reddit Dataset (Cleaned)") and is not included in this repo. Download it and update `file_path` in the notebooks to point to it.

## Approach

**1. TF-IDF baselines** — [`notebooks/01_tfidf_baselines.ipynb`](notebooks/01_tfidf_baselines.ipynb)
- Preprocessing: lowercasing, punctuation and number removal, English stop-word removal, WordNet lemmatisation (NLTK)
- TF-IDF vectorisation (top 5,000 features)
- Classifiers: KNN, SVM, Logistic Regression, XGBoost
- 80/20 train/test split

**2. RoBERTa + CNN** — notebooks [`02`](notebooks/02_roberta_cnn_10_epochs.ipynb), [`03`](notebooks/03_roberta_cnn_15_epochs.ipynb), [`04`](notebooks/04_roberta_cnn_20_epochs.ipynb)
- `roberta-base` (Hugging Face Transformers) used as a frozen encoder to produce contextual token embeddings
- CNN head: two 1D convolution layers (768 → 256 → 128 channels) with ReLU and max-pooling, followed by a fully connected layer with a sigmoid output
- Max sequence length 256, batch size 16, Adam optimiser (learning rate 1e-5)
- 80/10/10 train/validation/test split; trained for 10, 15 and 20 epochs to study the effect of training length
- Evaluation: accuracy, precision, recall, F1 and per-class confusion counts

## Tech stack

Python · PyTorch · Hugging Face Transformers · scikit-learn · XGBoost · NLTK · pandas · Google Colab (GPU)

## Running the notebooks

```bash
pip install -r requirements.txt
```

Then open the notebooks in Jupyter or Google Colab. A GPU is recommended for the RoBERTa notebooks.

## Note

This is an academic project. It is not a diagnostic tool and should not be used to assess anyone's mental health.
