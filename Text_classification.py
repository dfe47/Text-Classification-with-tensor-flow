# Text Classification using TensorFlow - IMDB Dataset

import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Step 1: Load the dataset
df = pd.read_csv('IMDB Dataset.csv')  # Make sure CSV is in the same folder
print("First 5 rows of dataset:")
print(df.head())

# Step 2: Preprocess text
texts = df['review'].values
labels = df['sentiment'].values

# Encode labels to numbers: positive=1, negative=0
le = LabelEncoder()
labels = le.fit_transform(labels)

# Tokenize text
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
padded_sequences = pad_sequences(sequences, padding='post', maxlen=100)

# Step 3: Split into train and test
X_train, X_test, y_train, y_test = train_test_split(padded_sequences, labels, test_size=0.2, random_state=42)

# Step 4: Build the TensorFlow model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim=5000, output_dim=16, input_length=100),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# Step 5: Train the model
history = model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

# Step 6: Test on a sample review
sample_review = ["This movie was amazing! I loved it."]
sequence = tokenizer.texts_to_sequences(sample_review)
padded = pad_sequences(sequence, padding='post', maxlen=100)
prediction = model.predict(padded)

print(f"Prediction probability (1=positive, 0=negative): {prediction[0][0]}")

# Optional: Plot training history
import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='train_accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.legend()
plt.title("Model Accuracy over Epochs")
plt.show()
