import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
from transformers import TFAutoModel

MAX_LENGTH = 104
BATCH_SIZE = 16

bert = TFAutoModel.from_pretrained("bert-base-cased", from_pt=False)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)

input_ids = tf.keras.layers.Input(shape=(MAX_LENGTH,), name="input_ids", dtype="int32")
mask = tf.keras.layers.Input(shape=(MAX_LENGTH,), name="attention_mask", dtype="int32")


bert_output = bert.bert(input_ids, attention_mask=mask)
embedding = bert_output[1]

x = tf.keras.layers.Dense(1024, activation="relu")(embedding)
x = tf.keras.layers.Dropout(0.3)(x)
y = tf.keras.layers.Dense(4, activation="softmax")(x)

model = tf.keras.Model(inputs=[input_ids, mask], outputs=y)
bert.trainable = True

optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)
loss = tf.keras.losses.SparseCategoricalCrossentropy()
acc = tf.keras.metrics.SparseCategoricalAccuracy()

model.compile(optimizer=optimizer, loss=loss, metrics=[acc])

element_spec = (
    {
        "input_ids": tf.TensorSpec(
            shape=(BATCH_SIZE, MAX_LENGTH), dtype=tf.int64, name=None
        ),
        "attention_mask": tf.TensorSpec(
            shape=(BATCH_SIZE, MAX_LENGTH), dtype=tf.int64, name=None
        ),
    },
    tf.TensorSpec(shape=(BATCH_SIZE,), dtype=tf.int64, name=None),
)
train = tf.data.Dataset.load("train", element_spec=element_spec)
val = tf.data.Dataset.load("val", element_spec=element_spec)

model.fit(train, validation_data=val, epochs=8, callbacks=[early_stop])
model.save("main-model")
