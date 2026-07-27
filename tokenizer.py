import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer

df = pd.read_csv("twitter_training.csv", header=None)
df = df.dropna(subset=[3])

tokenizer = BertTokenizer.from_pretrained("bert-base-cased")
tokens = tokenizer(
    df[3].to_list(),
    add_special_tokens=True,
    truncation=True,
    max_length=104,
    padding="max_length",
    return_tensors="np",
)

np.save("xids.npy", tokens["input_ids"])
np.save("xmask.npy", tokens["attention_mask"])

encoder = LabelEncoder()
labels = encoder.fit_transform(df[2])
np.save("labels.npy", labels)
