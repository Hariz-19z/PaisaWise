# 💰 PaisaWise — AI-Powered Personal Finance Intelligence

**PaisaWise** is an AI/ML-powered personal finance application designed to help users understand their spending habits, categorize financial transactions, monitor expenses, and identify potentially suspicious or unusual financial activities.

Instead of functioning as just another expense tracker, PaisaWise combines Machine Learning, Natural Language Processing, and anomaly detection to transform raw financial transaction data into meaningful financial insights.

The project focuses on building an intelligent and adaptive financial system that can improve its predictions using user feedback.

---

## 🚀 Key Features

### 1. Intelligent Transaction Categorization
- Automatically classifies financial transactions into relevant financial categories.
- Uses Natural Language Processing and TF-IDF for text-based feature extraction.
- Machine Learning models predict transaction categories and spending subcategories.
- Reduces the need for manual transaction classification.

### 2. Financial Spending Analysis
- Analyzes income, expenses, debits, and credits.
- Provides insights into spending patterns and financial activity.
- Identifies category-wise and monthly spending trends.
- Uses data visualization to make financial information easier to understand.

### 3. AI-Based Anomaly Detection
- Implements **Isolation Forest** for unsupervised anomaly detection.
- Identifies potentially unusual transactions based on transaction patterns.
- Uses engineered features such as:
  - Transaction amount.
  - Merchant frequency.
  - Amount-based statistical features.
  - Transaction behaviour patterns.
- Helps distinguish between normal and potentially suspicious financial activities.

### 4. User Feedback and Model Retraining
- Allows users to review and provide feedback on transaction predictions.
- Maintains a separate working copy of the dataset instead of modifying the original data.
- Recalculates engineered features after user corrections.
- Supports model retraining using the updated dataset.
- Enables the system to improve its transaction classification through user-confirmed feedback.

---

## 🧠 Machine Learning Architecture

PaisaWise integrates multiple Machine Learning approaches to handle different financial tasks.

| Component | Technique |
|---|---|
| Text Feature Extraction | TF-IDF |
| Transaction Categorization | Supervised Machine Learning |
| Spending Subcategorization | Supervised Machine Learning |
| Anomaly Detection | Isolation Forest |
| Feature Engineering | Statistical and Behavioural Features |
| Model Persistence | Joblib |

### ML Pipeline

1. Financial transaction data is collected and processed.
2. Data cleaning and preprocessing are performed.
3. Relevant transaction features are extracted.
4. TF-IDF transforms transaction descriptions into numerical representations.
5. Supervised ML models predict financial categories and subcategories.
6. Isolation Forest identifies potentially anomalous transactions.
7. User feedback can be incorporated into a separate training dataset.
8. Features are recalculated and models can be retrained using the updated data.

---

## 🛠️ Technology Stack

**Programming Language**
- Python

**Machine Learning & Data Science**
- Scikit-learn
- NumPy
- Pandas

**Natural Language Processing**
- TF-IDF
- Scikit-learn Text Processing

**Data Visualization**
- Matplotlib
- Seaborn

**Model Persistence**
- Joblib

**Development Tools**
- Git
- GitHub
- Jupyter Notebook
- Visual Studio Code

---

## Future Scope
adding Featured Ai chatbot or assistant to the dashboard connecting llm and Rag models 


## 📂 Project Structure

```text
PaisaWise/
│
├── data/                    # Local financial datasets (not public)
│
├── notebooks/               # ML development and experimentation
│
├── paisawise_artifacts/     # Locally stored trained ML models
│
├── src/                     # Application and ML source code
│
├── requirements.txt         # Project dependencies
│
├── .gitignore               # Excluded files and sensitive data
│
└── README.md                # Project documentation

