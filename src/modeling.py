import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)


# Phase 4: Model Building and Evaluation

# Feature scaling
def scale_features(X_train, X_val, X_test):
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, X_val, X_test, scaler


# Logistic Regression
def train_lr(X_train, y_train):
    model = LogisticRegression(class_weight="balanced")
    model.fit(X_train, y_train)
    return model


# Random Forest
def train_rf(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


# Support Vector Machine
def train_svm(X_train, y_train):
    model = SVC(kernel="rbf", C=10, class_weight="balanced")
    model.fit(X_train, y_train)
    return model


# Neural Network using BERT embeddings
def train_mlp(X_train, y_train):
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        alpha=0.001,
        max_iter=100,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


# Model evaluation
def evaluate_model(y_true, y_pred, y_binary, scores):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro"),
        "Recall": recall_score(y_true, y_pred, average="macro"),
        "F1-score": f1_score(y_true, y_pred, average="macro"),
        "ROC-AUC": roc_auc_score(y_binary, scores)
    }


# Save model
def save_model(model, path):
    joblib.dump(model, path)