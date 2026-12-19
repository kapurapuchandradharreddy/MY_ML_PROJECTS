
from sklearn.linear_model import LogisticRegression


def train_model(X_train, y_train):

    # Create Logistic Regression model
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=4
    )

    # Train model
    model.fit(X_train, y_train)

    print("\nModel Training Completed Successfully!")

    return model
