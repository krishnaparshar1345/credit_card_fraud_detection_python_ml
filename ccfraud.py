
# Credit Card Fraud Detection
# Using Logistic Regression


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score)


# 1. Load the dataset

print("Loading dataset...")
data = pd.read_csv('cc fraud.csv')

# Show first 5 rows to understand what the data looks like
print("\nFirst 5 rows of the dataset:")
print(data.head())

# Check dataset shape
print(f"\nDataset has {data.shape[0]} rows and {data.shape[1]} columns.")

# Check for missing values
print("\nMissing values in each column:")
print(data.isnull().sum())


# 2. Drop irrelevant column

# 'Time' column is not useful for modeling, so we drop it
data = data.drop("Time", axis=1)
print("\nDropped 'Time' column. Remaining columns:")
print(data.columns)


# 3. Define features and target

# Features (X) = all columns except 'Class'
# Target (y) = 'Class' column (0 = normal, 1 = fraud)
X = data.drop('Class', axis=1)
y = data['Class']


# 4. Split the dataset

# We split data into training and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nTraining set: {X_train.shape[0]} rows")
print(f"Test set: {X_test.shape[0]} rows")


# 5. Scale the 'Amount' column

# StandardScaler ensures the amount has mean=0 and std=1
# Scale AFTER splitting to avoid data leakage
scaler = StandardScaler()
X_train['Amount'] = scaler.fit_transform(X_train[['Amount']])
X_test['Amount'] = scaler.transform(X_test[['Amount']])


# 6. Train Logistic Regression

# Use 'class_weight=balanced' to handle class imbalance
log_model = LogisticRegression(
    max_iter=100000,
    random_state=42,
    class_weight='balanced'
)

print("\nTraining Logistic Regression model...")
log_model.fit(X_train, y_train)


# 7. Make predictions

y_pred = log_model.predict(X_test)
y_prob = log_model.predict_proba(X_test)[:, 1]  # probability of fraud


# 8. Evaluate the model

print("\n--- Model Evaluation ---")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("ROC AUC Score:", round(roc_auc_score(y_test, y_prob), 4))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# 9. Visualize confusion matrix

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nNote: Recall is very important for fraud detection because we want to catch as many fraud cases as  many  fraud cases as possible.")