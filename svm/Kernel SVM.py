"""Support vector machine (polynomial degree 5) for customer purchase classification.

Originally started 4 June 2022 by LEO.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_PATH = Path(__file__).with_name("Social_Network_Ads.csv")
MODEL_NAME = "Support vector machine (polynomial degree 5)"


def load_data():
    data = pd.read_csv(DATA_PATH)
    X = data[["Age", "EstimatedSalary"]].to_numpy(dtype=float)
    y = data["Purchased"].to_numpy()
    if not np.isfinite(X).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected finite features and binary purchase labels.")
    return X, y.astype(int)


def split_data(X, y):
    return train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)


def build_model():
    return make_pipeline(StandardScaler(), SVC(kernel="poly", degree=5, random_state=0))


def cv_splitter():
    return StratifiedKFold(n_splits=10, shuffle=True, random_state=0)


def evaluate(model, X_train, X_test, y_train, y_test):
    # Each CV fold fits its own model and any preprocessing, using training rows only.
    cv = cross_val_score(model, X_train, y_train, cv=cv_splitter(), scoring="accuracy")
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    accuracy = accuracy_score(y_test, predicted)
    return {
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]),
        "accuracy": accuracy,
        "error_rate": 1 - accuracy,
        "precision": precision_score(y_test, predicted, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, predicted, pos_label=1, zero_division=0),
        "cv_mean": cv.mean(),
        "cv_std": cv.std(),
    }


def plot_decision_regions(model, X_train, X_test, y_train, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    observed = np.vstack((X_train, X_test))
    margin = np.maximum(np.ptp(observed, axis=0) * 0.05, 1)
    lower = observed.min(axis=0) - margin
    upper = observed.max(axis=0) + margin
    xx, yy = np.meshgrid(
        np.linspace(lower[0], upper[0], 150),
        np.linspace(lower[1], upper[1], 150),
    )
    regions = model.predict(np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)
    colors = ["#356c9b", "#c66b32"]
    for ax, X, y, title in [
        (axes[0], X_train, y_train, "Training set"),
        (axes[1], X_test, y_test, "Test set"),
    ]:
        ax.contourf(xx, yy, regions, levels=[-0.5, 0.5, 1.5],
                    cmap=ListedColormap(colors), alpha=0.18)
        for value, name, color, marker in [(0, "Not purchased", colors[0], "o"),
                                            (1, "Purchased", colors[1], "^")]:
            ax.scatter(X[y == value, 0], X[y == value, 1], c=color,
                       marker=marker, s=23, label=name, alpha=0.8)
        ax.set(xlabel="Age", ylabel="Estimated salary", title=title,
               xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
        ax.legend(loc="best")
    fig.suptitle(MODEL_NAME)
    return fig


def main():
    parser = argparse.ArgumentParser(description=MODEL_NAME)
    parser.add_argument("--no-show", action="store_true", help="Run without opening a plot window.")
    args = parser.parse_args()
    X_train, X_test, y_train, y_test = split_data(*load_data())
    model = build_model()
    results = evaluate(model, X_train, X_test, y_train, y_test)
    print("Confusion matrix (rows: actual, columns: predicted; labels 0, 1):")
    print(results["confusion_matrix"])
    for label, key in [("Accuracy", "accuracy"), ("Error rate", "error_rate"),
                       ("Purchase precision", "precision"), ("Purchase recall", "recall"),
                       ("10-fold CV mean accuracy", "cv_mean"), ("10-fold CV std", "cv_std")]:
        print(f"{label}: {results[key]:.4f}")
    fig = plot_decision_regions(model, X_train, X_test, y_train, y_test)
    if args.no_show:
        fig.canvas.draw()
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
