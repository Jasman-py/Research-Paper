# ===== Baseline Model 1: TF-IDF + Logistic Regression =====
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

# ---------------------------
# Load datasets
# ---------------------------
train_df = pd.read_csv("training_dataset.csv")
test_df = pd.read_csv("generated_multilingual_test_200.csv")  # dev set
eval_df = pd.read_csv("youtube_processed3_200.csv")  # final hold-out


def plot_confusion(cm, classes, title):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.show()


def run_baseline(label_col, max_features=3000, ngram_range=(1, 2)):
    print(f"\n================= {label_col.upper()} =================")

    # Features
    X_train = train_df["clean_text"].astype(str)
    y_train = train_df[label_col].astype(str)

    X_test = test_df["clean_text"].astype(str)
    y_test = test_df[label_col].astype(str)

    X_eval = eval_df["clean_text"].astype(str)
    y_eval = eval_df[label_col].astype(str)

    # Vectorizer
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    X_eval_tfidf = tfidf.transform(X_eval)

    # Classifier
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', multi_class='auto')
    clf.fit(X_train_tfidf, y_train)

    # --- Dev/Test evaluation ---
    y_pred_test = clf.predict(X_test_tfidf)
    print("\n[DEV/TEST] Accuracy:", accuracy_score(y_test, y_pred_test))
    print(classification_report(y_test, y_pred_test))
    cm_test = confusion_matrix(y_test, y_pred_test, labels=clf.classes_)
    plot_confusion(cm_test, clf.classes_, f"Confusion Matrix (DEV) - {label_col}")

    # --- Final Hold-out evaluation ---
    y_pred_eval = clf.predict(X_eval_tfidf)
    print("\n[FINAL EVAL] Accuracy:", accuracy_score(y_eval, y_pred_eval))
    print(classification_report(y_eval, y_pred_eval))
    cm_eval = confusion_matrix(y_eval, y_pred_eval, labels=clf.classes_)
    plot_confusion(cm_eval, clf.classes_, f"Confusion Matrix (EVAL) - {label_col}")


# Run both tasks
run_baseline(label_col="sentiment")  # positive / negative / neutral
run_baseline(label_col="language")  # english / hindi / punjabi / hinglish / punglish
