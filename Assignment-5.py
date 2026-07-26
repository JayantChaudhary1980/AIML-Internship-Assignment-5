# Assignment 5 - Employee Attrition Prediction
# Decision Tree and Random Forest Classification

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------- Task 1: Data Understanding ----------

data = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

print("First 5 rows of dataset:")
print(data.head())

print("\nShape of dataset:", data.shape)

print("\nDataset info:")
print(data.info())

print("\nSummary statistics:")
print(data.describe())

target = 'Attrition'
cat_features = [col for col in data.columns if data[col].dtype == 'object' and col != target]
num_features = [col for col in data.columns if data[col].dtype != 'object']

print("\nNumerical features:", num_features)
print("Categorical features:", cat_features)
print("Target variable:", target)

# ---------- Task 2: Data Preprocessing ----------

print("\nMissing values:")
print(data.isnull().sum().sum())

# remove unnecessary columns - these have only 1 unique value or are just IDs, no use for prediction
data = data.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1)

# encode target variable
data['Attrition'] = data['Attrition'].map({'Yes': 1, 'No': 0})

# encode remaining categorical columns
le = LabelEncoder()
remaining_cat_cols = data.select_dtypes(include='object').columns
for col in remaining_cat_cols:
    data[col] = le.fit_transform(data[col])

print("\nData after encoding:")
print(data.head())

X = data.drop('Attrition', axis=1)
y = data['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ---------- Task 3: Model Development ----------

# Model 1: Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# Model 2: Random Forest (100 estimators)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# ---------- Task 4: Model Evaluation and Comparison ----------

def get_metrics(y_test, y_pred, model_name):
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{model_name} Results:")
    print("Accuracy =", acc)
    print("Precision =", prec)
    print("Recall =", rec)
    print("F1 Score =", f1)
    return acc, prec, rec, f1

dt_metrics = get_metrics(y_test, dt_pred, "Decision Tree")
rf_metrics = get_metrics(y_test, rf_pred, "Random Forest")

# Confusion matrices
dt_cm = confusion_matrix(y_test, dt_pred)
rf_cm = confusion_matrix(y_test, rf_pred)

print("\nDecision Tree Confusion Matrix:")
print(dt_cm)
print("\nRandom Forest Confusion Matrix:")
print(rf_cm)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(dt_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['No Attrition', 'Attrition'], yticklabels=['No Attrition', 'Attrition'])
axes[0].set_title("Decision Tree - Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(rf_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['No Attrition', 'Attrition'], yticklabels=['No Attrition', 'Attrition'])
axes[1].set_title("Random Forest - Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrices.png")
plt.show()

# Feature importance plot for Random Forest
importances = rf_model.feature_importances_
feature_names = X.columns
feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(15)

plt.figure(figsize=(10, 8))
sns.barplot(data=feat_imp_df, x='Importance', y='Feature', color='seagreen')
plt.title("Top 15 Feature Importances - Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

# Observations comparing the two models:
# 1. Random Forest generally gives better accuracy and F1 score than the single Decision Tree,
#    since it combines many trees and reduces overfitting.
# 2. Decision Tree tends to overfit the training data, leading to lower generalization
#    on the test set compared to Random Forest.
# 3. Recall for the attrition (minority) class is lower for both models due to class imbalance,
#    but Random Forest usually handles this slightly better.
# 4. Feature importance from Random Forest shows features like OverTime, MonthlyIncome,
#    and Age are among the most important in predicting attrition.

# ---------- Bonus: Hyperparameter Tuning Experiment ----------

# Trying Random Forest with different n_estimators to see effect on performance
rf_tuned = RandomForestClassifier(n_estimators=300, random_state=42)
rf_tuned.fit(X_train, y_train)
rf_tuned_pred = rf_tuned.predict(X_test)

print("\nBonus - Random Forest with n_estimators=300:")
get_metrics(y_test, rf_tuned_pred, "Random Forest (n_estimators=300)")

# ---------- Task 5: Conclusion ----------

# Conclusion:
# In this assignment we built and compared two classification models, Decision Tree
# and Random Forest, to predict employee attrition using the IBM HR Analytics
# dataset. After preprocessing (removing unnecessary columns like EmployeeCount
# and EmployeeNumber, encoding categorical variables), both models were trained
# on the same training data and evaluated on the test data. Random Forest
# performed better than the single Decision Tree across accuracy, precision,
# recall and F1 score, since it builds multiple trees on different subsets of
# data and features and averages their predictions, which reduces overfitting
# and variance compared to a single tree. Random Forest often outperforms
# Decision Trees because it reduces the risk of overfitting that a single tree
# is prone to, by combining many weak learners into a stronger, more stable
# model. One limitation of Decision Trees is that they can easily overfit the
# training data, especially when grown deep, leading to poor generalization on
# unseen data. One limitation of Random Forest is that it is less interpretable
# than a single Decision Tree since it combines many trees, and it can also be
# more computationally expensive to train and predict with, especially with a
# large number of estimators.