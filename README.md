# GenZ BERT: Twitter Sentiment Classification

This project fine-tunes `bert-base-cased` for four-class sentiment classification of tweets. The labels are derived from the training data and include the sentiment classes represented there (the included predictions use `Irrelevant`, `Neutral`, `Negative`, and `Positive`).

## Requirements

Use Python with the packages pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The scripts download the `bert-base-cased` tokenizer and model from Hugging Face on their first run.

## Data

The workflow expects `twitter_training.csv` and `twitter_validation.csv` in the working directory. Both files are read without a header; the tweet text is column 4 and the class label is column 3.

Rows without tweet text are discarded. `token_check.py` can be used to inspect token-length percentiles before choosing a maximum sequence length. The current pipeline uses a maximum length of 104 tokens.

## Run the workflow

Run each command from this project’s working directory, in order:

```bash
python tokenizer.py
python input.py
python train.py
python test.py
```

1. `tokenizer.py` tokenizes the training tweets and label-encodes their classes. It writes `xids.npy`, `xmask.npy`, and `labels.npy`.
2. `input.py` shuffles, batches, and splits the encoded data into a 90/10 train/validation split, then saves the TensorFlow datasets as `train` and `val`.
3. `train.py` trains a BERT classifier with a 1,024-unit ReLU layer, dropout of 0.3, and a four-unit softmax output. It uses Adam (`2e-5`), batch size 16, up to 8 epochs, and early stopping on validation loss (patience 3). The trained model is saved as `main-model`.
4. `test.py` runs the saved model against the validation CSV and writes `predictions.csv` with the text, true label, predicted label, and confidence.

## Evaluation note

`test.py` prints accuracy and a confusion matrix before calculating F1, precision, and recall. Because this is a four-class task, the current calls to `f1_score`, `precision_score`, and `recall_score` need a multiclass `average` setting (for example, `average="weighted"`) to complete successfully with modern scikit-learn.

## Results

Evaluation on the validation set produced an accuracy of **0.9630**.

| Metric | Macro average | Weighted average |
| --- | ---: | ---: |
| F1 score | 0.9631 | 0.9631 |
| Precision | 0.9640 | 0.9635 |
| Recall | 0.9626 | 0.9630 |

### Confusion matrix

Rows are true labels and columns are predicted labels.

| True / Predicted | Irrelevant | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: | ---: |
| Irrelevant | 165 | 2 | 1 | 4 |
| Negative | 1 | 254 | 7 | 4 |
| Neutral | 2 | 0 | 275 | 8 |
| Positive | 3 | 0 | 5 | 269 |

## Generated artifacts

The NumPy arrays, TensorFlow datasets, saved model, and source Twitter CSVs are ignored by Git. `predictions.csv` is an example prediction export produced by the evaluation script.
