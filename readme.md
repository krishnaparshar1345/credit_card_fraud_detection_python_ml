
# 💳 Credit Card Fraud Detection

**Author:** Krishna Parashar

This project implements a **Credit Card Fraud Detection system** using **Logistic Regression**. It consists of:

1. **Python Script** – for training, evaluating, and testing the model via command-line.
2. **Streamlit UI** – interactive web app for predicting fraudulent transactions and visualizing results.

Both parts use the same dataset and model, making it a complete workflow from **training to interactive testing**.

---

## 🚀 Project Overview

**Objective:** Detect fraudulent credit card transactions and provide an interactive interface for testing.

**Tech Stack:**

* Python
* Pandas & NumPy
* Scikit-learn
* Matplotlib & Seaborn
* Streamlit (for UI)

**Dataset:**

* Credit Card Fraud Detection dataset

**Key Features:**

* Logistic Regression model trained to detect fraud
* Handles class imbalance with `class_weight='balanced'`
* Standardizes transaction amounts
* Model evaluation: Accuracy, Precision, Recall, F1, ROC-AUC
* Confusion matrix visualization
* Interactive Streamlit UI to test transactions
* Prioritizes Recall to catch fraudulent transactions

---

## 📂 Project Structure

```text
├── fraud_detection.py      # Training & evaluation script
├── app.py                  # Streamlit interactive UI
├── cc fraud.csv            # Credit card transactions dataset
├── README.md               # Project documentation
```

---

## 🧠 How It Works

1. **Data Loading & Preprocessing**

   * Load the dataset (`cc fraud.csv`)
   * Drop irrelevant columns (like `Time`)
   * Split data into training and test sets (80% train, 20% test)
   * Scale the `Amount` column using `StandardScaler`

2. **Model Training**

   * Logistic Regression with `class_weight='balanced'`
   * Train on training set
   * Evaluate on test set

3. **Evaluation Metrics**

   * Accuracy
   * Precision
   * Recall
   * F1 Score
   * ROC-AUC
   * Confusion matrix

4. **Streamlit UI**

   * Load the trained model
   * Display model evaluation metrics
   * Visualize confusion matrix
   * Allow users to input transaction amounts and predict fraud probability

---

## 📊 Example Outputs

**CLI Script:**

```text
Accuracy: 0.9775
Precision: 0.86
Recall: 0.75
F1 Score: 0.80
ROC-AUC: 0.96
```

**Streamlit UI:**

* Input transaction amount: 5000
* Output: ⚠ Fraud Detected! Probability: 0.87

> **Note:** Recall is very important to ensure as many fraudulent transactions as possible are caught.

---

## ⚙️ Installation & Setup

1. **Clone the Repository**

```bash
git clone https://github.com/your-username/your-repo.git
cd your-repo
```

2. **Install Dependencies**

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit
```

3. **Run the Projects**

* CLI Script:

```bash
python fraud_detection.py
```

* Streamlit UI:

```bash
streamlit run app.py
```

Open the Streamlit app in your browser:

```text
http://localhost:8501
```

---

## 🔮 Future Improvements

* Use advanced models like **Random Forest**, **XGBoost**, or **Neural Networks**
* Deploy Streamlit app to the cloud (Heroku, Streamlit Cloud)
* Allow multi-feature custom transaction testing in UI
* Add feature importance visualization

---

## 📜 License

Educational project – free to use and modify.

---

## 👨‍💻 Author

**Krishna Parashar**
Machine Learning & AI Enthusiast 🚀


