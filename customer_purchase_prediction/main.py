
# 1. IMPORT LIBRARIES

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score
)


# 2. CREATE IMAGES FOLDER

os.makedirs("images", exist_ok=True)


# 3. LOAD DATASET

df = pd.read_csv("online_shoppers_intention.csv")

print("\nFIRST FIVE ROWS:")
print(df.head())


# 4. UNDERSTAND DATASET

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nDATASET INFORMATION:")
df.info()

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())


# 5. TARGET VARIABLE DISTRIBUTION

print("\nPURCHASE DISTRIBUTION:")
print(df["Revenue"].value_counts())

print("\nPURCHASE PERCENTAGES:")
print(df["Revenue"].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Revenue")

plt.title("Purchase vs Non-Purchase Sessions")
plt.xlabel("Purchase Completed")
plt.ylabel("Number of Sessions")

plt.tight_layout()
plt.savefig("images/01_purchase_distribution.png", dpi=300)
plt.show()


# 6. VISITOR TYPE ANALYSIS

print("\nVISITOR TYPE DISTRIBUTION:")
print(df["VisitorType"].value_counts())

purchase_by_visitor = df.groupby("VisitorType")["Revenue"].mean() * 100

print("\nPURCHASE RATE BY VISITOR TYPE:")
print(purchase_by_visitor)

plt.figure(figsize=(8, 5))

purchase_by_visitor.plot(kind="bar")

plt.title("Purchase Rate by Visitor Type")
plt.xlabel("Visitor Type")
plt.ylabel("Purchase Rate (%)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("images/02_visitor_type.png", dpi=300)
plt.show()


# 7. PRODUCT BROWSING ANALYSIS

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Revenue",
    y="ProductRelated"
)

plt.title("Product Pages Visited vs Purchase")
plt.xlabel("Purchase Completed")
plt.ylabel("Product Pages Visited")

plt.tight_layout()
plt.savefig("images/03_product_browsing.png", dpi=300)
plt.show()


# 8. SEPARATE FEATURES AND TARGET

X = df.drop("Revenue", axis=1)
y = df["Revenue"]

print("\nINPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())


# 9. IDENTIFY CATEGORICAL AND NUMERICAL FEATURES

categorical_features = X.select_dtypes(
    include=["object", "bool", "category"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCATEGORICAL FEATURES:")
print(categorical_features)

print("\nNUMERICAL FEATURES:")
print(numerical_features)


# 10. SPLIT TRAINING AND TESTING DATA

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA SHAPE:")
print(X_train.shape)

print("\nTESTING DATA SHAPE:")
print(X_test.shape)


# 11. CREATE PREPROCESSOR

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)


# 12. CREATE DECISION TREE MODEL

decision_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=10,
    class_weight=None,
    random_state=42
)


# 13. CREATE MACHINE LEARNING PIPELINE

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", decision_tree)
    ]
)


# 14. TRAIN THE MODEL

print("\nMODEL TRAINING STARTED...")

model.fit(X_train, y_train)

print("Decision Tree training completed!")


# 15. MAKE PREDICTIONS

y_pred = model.predict(X_test)

print("\nACTUAL VALUES:")
print(y_test.head(10).tolist())

print("\nPREDICTED VALUES:")
print(y_pred[:10])


# 16. EVALUATE MODEL PERFORMANCE

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=True,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=True,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=True,
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE:")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Balanced Accuracy:", round(balanced_accuracy, 4))


# 17. CLASSIFICATION REPORT

print("\nCLASSIFICATION REPORT:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[False, True],
        target_names=["No Purchase", "Purchase"],
        zero_division=0
    )
)


# 18. CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[False, True]
)

print("\nCONFUSION MATRIX:")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Purchase", "Purchase"],
    yticklabels=["No Purchase", "Purchase"]
)

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("images/04_confusion_matrix.png", dpi=300)
plt.show()


# 19. VISUALIZE DECISION TREE

trained_tree = model.named_steps["classifier"]

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

plt.figure(figsize=(24, 12))

plot_tree(
    trained_tree,
    feature_names=feature_names,
    class_names=["No Purchase", "Purchase"],
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Customer Purchase Prediction - Decision Tree")

plt.tight_layout()
plt.savefig("images/05_decision_tree.png", dpi=300)
plt.show()


# 20. FEATURE IMPORTANCE

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": trained_tree.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES:")
print(importance.head(10))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.tight_layout()
plt.savefig("images/06_feature_importance.png", dpi=300)
plt.show()


# 21. PREDICT A NEW CUSTOMER

new_customer = pd.DataFrame([{
    "Administrative": 2,
    "Administrative_Duration": 50.0,
    "Informational": 1,
    "Informational_Duration": 30.0,
    "ProductRelated": 15,
    "ProductRelated_Duration": 500.0,
    "BounceRates": 0.02,
    "ExitRates": 0.04,
    "PageValues": 10.0,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False
}])

prediction = model.predict(new_customer)

print("\nNEW CUSTOMER PREDICTION:")

if prediction[0]:
    print("Customer is predicted to purchase.")
else:
    print("Customer is predicted not to purchase.")


# 22. PREDICTION PROBABILITIES

probabilities = model.predict_proba(new_customer)

print("\nPREDICTION PROBABILITIES:")

for class_name, probability in zip(
    model.named_steps["classifier"].classes_,
    probabilities[0]
):
    print(f"{class_name}: {probability:.4f}")


# 23. PROJECT COMPLETED

print("\nALL GRAPHS SAVED IN THE IMAGES FOLDER.")
print("CUSTOMER PURCHASE PREDICTION COMPLETED!")
