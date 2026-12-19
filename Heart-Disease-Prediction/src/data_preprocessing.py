
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data():

    # 1. Load dataset
    df = pd.read_csv("dataset/framingham.csv")

    print("Original Dataset Shape:", df.shape)
    print("\nFirst 5 Records:")
    print(df.head())

    # 2. Remove unnecessary column
    df.drop(columns=["education"], inplace=True, errors="ignore")

    # 3. Rename column
    df.rename(columns={"male": "Sex_male"}, inplace=True)

    # 4. Check missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # 5. Remove missing values
    df.dropna(inplace=True)

    print("\nCleaned Dataset Shape:", df.shape)

    # 6. Select input features
    features = [
        "age",
        "Sex_male",
        "cigsPerDay",
        "totChol",
        "sysBP",
        "glucose"
    ]

    X = df[features]
    y = df["TenYearCHD"]

    # 7. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=4,
        stratify=y
    )

    # 8. Feature scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("\nTraining Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    load_and_preprocess_data()
