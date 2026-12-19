
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay
)


def evaluate_model(model, X_test, y_test):

    # Make predictions
    y_pred = model.predict(X_test)

    # Get prediction probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["No CHD", "CHD"],
        yticklabels=["No CHD", "CHD"]
    )

    plt.title("Logistic Regression Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("outputs/confusion_matrix.png")
    plt.show()

    # ROC-AUC
    auc = roc_auc_score(y_test, y_prob)

    print("\nROC-AUC Score:", round(auc, 4))

    # ROC Curve
    RocCurveDisplay.from_predictions(y_test, y_prob)

    plt.title("ROC Curve")
    plt.savefig("outputs/roc_curve.png")
    plt.show()
