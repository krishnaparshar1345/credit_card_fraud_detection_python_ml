
# CREDIT CARD FRAUD DETECTION - STUDENT UI
# Using Logistic Regression + Streamlit


# 1 Import Libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# 2 Page Title
st.title("💳 Credit Card Fraud Detection")
st.write("This app uses Logistic Regression to detect fraudulent transactions.")

# 3️Load Dataset
st.header("Step 1: Load Dataset")

data = pd.read_csv("cc fraud.csv")

st.write("First 5 rows of the dataset:")
st.write(data.head())

# 4 Drop Unnecessary Column
if "Time" in data.columns:
    data = data.drop("Time", axis=1)

# 5 Define Features and Target
X = data.drop("Class", axis=1)
y = data["Class"]

# 6️Split the Data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y   # keeps fraud ratio same
)

st.success("Data successfully split into Training and Testing sets.")

# 7 Scale the 'Amount' Column
scaler = StandardScaler()

X_train["Amount"] = scaler.fit_transform(X_train[["Amount"]])
X_test["Amount"] = scaler.transform(X_test[["Amount"]])

# 8 Train Logistic Regression Model
st.header("Step 2: Train Model")

model = LogisticRegression(
    max_iter=100000,
    class_weight="balanced"   # important for fraud detection
)

model.fit(X_train, y_train)

st.success("Model training completed!")

# Make Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate Model
st.header("Step 3: Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

st.write(f"Accuracy: {accuracy:.4f}")
st.write(f"Precision: {precision:.4f}")
st.write(f"Recall (Important for Fraud): {recall:.4f}")
st.write(f"F1 Score: {f1:.4f}")
st.write(f"ROC-AUC Score: {roc_auc:.4f}")

st.info("Recall is very important because we want to catch as many fraud cases as possible.")

# 1️⃣1️Confusion Matrix
st.header("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig)

# 1️⃣2 Test Your Own Transaction
st.header("Step 4: Test a Transaction")

amount = st.number_input("Enter Transaction Amount", min_value=0.0)

if st.button("Predict"):
    # Create a sample transaction using average values
    sample = X_train.mean().values.reshape(1, -1)

    # Replace amount value
    sample[0][-1] = scaler.transform([[amount]])[0][0]

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]

    if prediction == 1:
        st.error(f"⚠ Fraud Detected! Probability: {probability:.2f}")
    else:
        st.success(f"✅ Normal Transaction. Fraud Probability: {probability:.2f}")

st.write("-----")
st.write("credit card fraud detection")
#python -m streamlit run app.py