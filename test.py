import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer

MAX_LENGTH = 104


model = tf.keras.models.load_model("main-model", compile=False)

tokenizer = BertTokenizer.from_pretrained("bert-base-cased")

df = pd.read_csv("twitter_validation.csv", header=None)
df = df.dropna(subset=[3])

tokens = tokenizer(
    df[3].to_list(),
    add_special_tokens=True,
    truncation=True,
    max_length=MAX_LENGTH,
    padding="max_length",
    return_tensors="np",
)

pred = model.predict(
    {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]},
    batch_size=16,
)
y_pred = np.argmax(pred, axis=1)
confidence = np.max(pred, axis=1)


train_df = pd.read_csv("twitter_training.csv", header=None)
train_df = train_df.dropna(subset=[3])
encoder = LabelEncoder()
encoder.fit(train_df[2])
class_name = encoder.classes_

known_labels = set(encoder.classes_)
df = df[df[2].isin(known_labels)]
y_true = encoder.transform(df[2])

results = pd.DataFrame(
    {
        "text": df[3].to_list(),
        "true_label": [class_name[i] for i in y_true],
        "predicted_label": [class_name[i] for i in y_pred[: len(y_true)]],
        "confidence": confidence[: len(y_true)],
    }
)
results.to_csv("predictions.csv", index=False)

acc = accuracy_score(y_true, y_pred)
print(f"Accuracy_score={acc:.4f}\n")

print("Confusion matrix\n")
cm = confusion_matrix(y_true, y_pred)
cm_df = pd.DataFrame(cm, index=class_name, columns=class_name)
print(cm_df)

f1_scores = f1_score(y_true, y_pred)
print(f"\nF1 score={f1_scores:.4f}")

precision_scores = precision_score(y_true, y_pred)
print(f"Precision Score={precision_scores:.4f}")

recall_scores = recall_score(y_true, y_pred)
print(f"Recall Score={recall_scores:.4f}")
