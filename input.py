
import pandas as pd
import numpy as np
import tensorflow as tf

labels = np.load("labels.npy")
Xids = np.load("xids.npy")
Xmask = np.load("xmask.npy")

dataset = tf.data.Dataset.from_tensor_slices((Xids, Xmask, labels))


def mapping(input_ids, mask, labels):
    return {"input_ids": input_ids, "attention_mask": mask}, labels


dataset = dataset.map(mapping)

batch_size = 32
dataset = dataset.shuffle(10000).batch(batch_size=batch_size, drop_remainder=True)
split = 0.9
size = int((Xids.shape[0] / batch_size) * split)
train = dataset.take(size)
val = dataset.skip(size)
tf.data.Dataset.save(train, "train")
tf.data.Dataset.save(val, "val")
