# PaisaWise — Youth & Student Personal Finance, ML Analytics & Future Budget Planner

PaisaWise transforms raw Indian bank statement PDFs into verified financial analytics, categorical spending insights, anomaly alerts, monthly budget tracking, and an actionable **Future Savings Goal Planner** designed specifically for youths and students.

## Project Structure

```
paisawise/
├── PaisaWise_End_to_End_ML_Notebook.ipynb   # Completed, executed end-to-end ML & Analytics notebook (Colab & Local ready)
├── paisawise_core.py                        # Shared PDF parser, feature engineering, ML inference, budget & future planner engine
├── app.py                                   # Interactive Streamlit dashboard (PDF upload + live ML integration)
├── requirements.txt                         # Python dependencies
├── data/
│   ├── Indian_Bank_Statement_Sep_Dec_2026.pdf
│   ├── paisawise_category_review_template.csv
│   ├── paisawise_category_review_verified.csv
│   ├── paisawise_transactions_processed_private.csv
│   └── paisawise_transactions_sanitised.csv
└── paisawise_artifacts/
    ├── transaction_category_pipeline.joblib     # Financial Category Classifier (Random Forest, 5-Fold CV F1 = 0.9578)
    ├── spending_subcategory_pipeline.joblib     # Spending Subcategory Classifier (Linear SVM, 5-Fold CV F1 = 0.7858)
    ├── isolation_forest.joblib                  # Isolation Forest Anomaly Detector
    └── paisawise_config.json                    # Deployment metadata & feature contracts
```

## Quick Start

```bash
# Activate the virtual environment
source .venv/bin/activate

# Launch the interactive Streamlit application
streamlit run app.py
```

## Privacy Note

Never commit your personal bank statement PDFs, private transaction CSVs (`*_private.csv`), or trained `.joblib` artifacts containing personal counterparty vocabulary to a public repository. Use `paisawise_transactions_sanitised.csv` for sharing or demos.
