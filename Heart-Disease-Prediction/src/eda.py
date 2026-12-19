
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


def perform_eda():

    # Load dataset
    df = pd.read_csv("dataset/framingham.csv")

    df.drop(columns=["education"], inplace=True, errors="ignore")
    df.rename(columns={"male": "Sex_male"}, inplace=True)
    df.dropna(inplace=True)

    os.makedirs("outputs", exist_ok=True)

    # Graph 1: CHD Distribution
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="TenYearCHD",
        hue="TenYearCHD",
        palette="viridis",
        legend=False
    )

    plt.title("10-Year Heart Disease Distribution")
    plt.xlabel("TenYearCHD (0 = No, 1 = Yes)")
    plt.ylabel("Number of Patients")

    plt.savefig("outputs/chd_distribution.png")
    plt.show()

    # Graph 2: Correlation Heatmap
    plt.figure(figsize=(12, 8))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")
    plt.savefig("outputs/correlation_heatmap.png")
    plt.show()

    # Graph 3: Age Distribution
    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=df,
        x="age",
        bins=20,
        kde=True
    )

    plt.title("Patient Age Distribution")
    plt.savefig("outputs/age_distribution.png")
    plt.show()


if __name__ == "__main__":
    perform_eda()
