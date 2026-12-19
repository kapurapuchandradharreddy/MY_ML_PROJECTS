
from src.data_preprocessing import load_and_preprocess_data
from src.eda import perform_eda
from src.model_training import train_model
from src.evaluation import evaluate_model

import joblib
import os


def main():

    print("================================")
    print(" HEART DISEASE PREDICTION")
    print("================================")

    # 1. EDA
    print("\nPerforming EDA...")
    perform_eda()

    # 2. Preprocessing
    print("\nPreprocessing Dataset...")

    X_train, X_test, y_train, y_test, scaler = (
        load_and_preprocess_data()
    )

    # 3. Model Training
    print("\nTraining Logistic Regression...")

    model = train_model(X_train, y_train)

    # 4. Evaluation
    print("\nEvaluating Model...")

    evaluate_model(model, X_test, y_test)

    # 5. Save model
    os.makedirs("outputs", exist_ok=True)

    joblib.dump(model, "outputs/heart_disease_model.pkl")
    joblib.dump(scaler, "outputs/scaler.pkl")

    print("\nModel saved successfully!")
    print("\nProject Completed!")


if __name__ == "__main__":
    main()
