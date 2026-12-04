import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    classification_report, confusion_matrix
)


# ---------------------------------
# Load Dataset
# ---------------------------------
df = pd.read_csv("dataset.csv")
print(df)
print(df.head())

print("Dataset Shape:", df.shape)  # Shape of dataset

print("Columns:\n", df.columns)   # Column names

print(df.info())      # Data types


print(df.describe())


plt.figure(figsize=(5,4))
sns.countplot(
    x='Result',
    data=df,
    palette=['#1f77b4', '#ff7f0e']   # Blue & Orange
)
plt.title("Class Distribution (Phishing vs Legitimate)")
plt.xlabel("Class Label")
plt.ylabel("Count")
plt.show()


df.hist(figsize=(16,10), bins=30)
plt.suptitle("Feature Distribution")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12,8))
corr = df.corr()

sns.heatmap(
    corr,
    cmap='coolwarm',
    linewidths=0.5
)
plt.title("Feature Correlation Heatmap")
plt.show()

df.groupby('Result').mean().T   # mean feature values grouped by class
df.isnull().sum()   # Missing values count

plt.figure(figsize=(12,6))
sns.boxplot(data=df.drop(columns=['Result']))
plt.xticks(rotation=90)
plt.title("Outlier Analysis Using Boxplot")
plt.show()
x = df.drop(columns=['index', 'Result'])  # features
y = df['Result']   # target variable







X = df.drop(columns=['index', 'Result'])
y = df['Result'].replace({-1: 0})  # convert {-1,1} → {0,1}

# ---------------------------------
# Train-Test Split
# ---------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------
# Feature Scaling
# ---------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------
# Models (Tuned)
# ---------------------------------
dt = DecisionTreeClassifier(
    max_depth=6,
    min_samples_split=8,
    min_samples_leaf=4,
    random_state=42
)

svm = SVC(
    kernel='rbf',
    C=10,
    gamma='scale',
    probability=True,
    random_state=42
)

rf = RandomForestClassifier(
    n_estimators=800,              # More trees → better generalization
    max_depth=None,                # Let trees grow fully
    min_samples_split=2,
    min_samples_leaf=1,
    max_features='sqrt',           # Best default for classification
    class_weight='balanced',       # Handles class imbalance
    bootstrap=True,
    random_state=42,
    n_jobs=-1                      # Faster + consistent
)
models = {
    "Decision Tree": dt,
    "SVM": svm,
    "Random Forest": rf
}

results = {}

# ---------------------------------
# Train, Predict, Evaluate
# ---------------------------------
for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    results[name] = {
        "accuracy": accuracy,
        "auc": auc,
        "fpr": fpr,
        "tpr": tpr
    }

    print(f"\n{name}")
    print(f"Accuracy : {accuracy:.2f}")
    
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    plt.figure(figsize=(4,3))
    sns.heatmap(confusion_matrix(y_test, y_pred),
                annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

 
# ---------------------------------
# Accuracy Comparison Bar Chart
# ---------------------------------
acc_df = pd.DataFrame({
    "Model": results.keys(),
    "Accuracy": [results[m]["accuracy"] for m in results]
})

plt.figure(figsize=(6,4))
sns.barplot(x="Model", y="Accuracy", data=acc_df)
plt.ylim(0.85, 1.0)
plt.title("Accuracy Comparison")
plt.show()




# ---------------------------------
# ROC Curve Comparison
# ---------------------------------
plt.figure(figsize=(8,6))

for name in results:
    plt.plot(
        results[name]["fpr"],
        results[name]["tpr"],
        linewidth=2,
        label=f"{name} (AUC = {results[name]['auc']:.2f}, Acc = {results[name]['accuracy']*100:.2f}%)"
    )

# Diagonal line (Random Classifier)
plt.plot([0, 1], [0, 1], 'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison (Decision Tree vs SVM vs Random Forest)")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
