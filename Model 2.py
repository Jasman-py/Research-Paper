# ===== Model 2: LSTM for Sentiment & Language =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

# ---------------------------
# Load datasets
# ---------------------------
train_df = pd.read_csv("training_dataset.csv")
test_df  = pd.read_csv("generated_multilingual_test_200.csv")
eval_df  = pd.read_csv("youtube_processed3_200.csv")  # or your manual 100-labeled file


# ---------------------------
# Function: Train & Evaluate
# ---------------------------
def run_lstm(label_col, max_words=5000, max_len=30, embed_dim=100, epochs=8, batch_size=16):
    print(f"\n================= {label_col.upper()} (LSTM) =================")

    # Prepare text and labels
    X_train, y_train = train_df['clean_text'], train_df[label_col]
    X_test, y_test   = test_df['clean_text'], test_df[label_col]
    X_eval, y_eval   = eval_df['clean_text'], eval_df[label_col]

    # Encode labels on ALL datasets → ensures consistency
    le = LabelEncoder()
    le.fit(pd.concat([train_df[label_col], test_df[label_col], eval_df[label_col]]))

    y_train_enc = le.transform(y_train)
    y_test_enc  = le.transform(y_test)
    y_eval_enc  = le.transform(y_eval)
    num_classes = len(le.classes_)

    # Tokenize text
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)

    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_len, padding='post')
    X_test_seq  = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=max_len, padding='post')
    X_eval_seq  = pad_sequences(tokenizer.texts_to_sequences(X_eval), maxlen=max_len, padding='post')

    # Build LSTM model
    model = Sequential([
        Embedding(input_dim=max_words, output_dim=embed_dim, input_length=max_len),
        LSTM(128, return_sequences=False),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(loss='sparse_categorical_crossentropy',
                  optimizer='adam', metrics=['accuracy'])

    # Train model
    history = model.fit(X_train_seq, y_train_enc,
                        validation_data=(X_test_seq, y_test_enc),
                        epochs=epochs, batch_size=batch_size, verbose=1)

    # --- Training Curves ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title(f"{label_col.upper()} - Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f"{label_col.upper()} - Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

    # --- Evaluation ---
    def evaluate(split_name, X_seq, y_true_enc, y_true):
        y_pred_probs = model.predict(X_seq)
        y_pred = np.argmax(y_pred_probs, axis=1)

        labels = np.arange(len(le.classes_))  # force consistent label space
        print(f"\n[{split_name}] Accuracy:", accuracy_score(y_true_enc, y_pred))
        print(classification_report(y_true_enc, y_pred, labels=labels, target_names=le.classes_))

        cm = confusion_matrix(y_true_enc, y_pred, labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title(f"Confusion Matrix - {split_name} ({label_col})")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.show()

    # Evaluate on Test/Dev and Eval sets
    evaluate("DEV/TEST", X_test_seq, y_test_enc, y_test)
    evaluate("FINAL EVAL", X_eval_seq, y_eval_enc, y_eval)


# ---------------------------
# Run for Sentiment and Language
# ---------------------------
run_lstm(label_col="sentiment")  # Sentiment classification
run_lstm(label_col="language")   # Language classification
