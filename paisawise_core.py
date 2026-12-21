"""
PaisaWise Core Engine
Shared PDF parsing, feature engineering, ML inference, anomaly detection,
budget calculation engine, and youth/student future savings planner.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import pdfplumber


# ---------------------------------------------------------------------------
# 1. Taxonomy & Defaults
# ---------------------------------------------------------------------------

VALID_FINANCIAL_CATEGORIES = [
    "Income",
    "Expense",
    "Transfer",
    "Cash Deposit",
    "Cash Withdrawal",
    "Refund",
    "Financial Commitment",
    "Interest Income",
    "Unidentified",
]

EXPENSE_SUBCATEGORIES = [
    "Groceries",
    "Shopping",
    "Food & Dining",
    "Healthcare",
    "Bills & Services",
    "Transport & Commute",
    "Local Shops & Misc",
]

# Needs vs Wants mapping for the 50/30/20 student/youth budgeting framework
SUBCATEGORY_BUCKET = {
    "Groceries": "Needs",
    "Healthcare": "Needs",
    "Bills & Services": "Needs",
    "Transport & Commute": "Needs",
    "Food & Dining": "Wants",
    "Shopping": "Wants",
    "Local Shops & Misc": "Wants",
}

DEFAULT_STUDENT_MONTHLY_BUDGET = {
    "Groceries": 5000.0,
    "Shopping": 2500.0,
    "Food & Dining": 1000.0,
    "Healthcare": 600.0,
    "Bills & Services": 1200.0,
    "Transport & Commute": 500.0,
    "Local Shops & Misc": 1500.0,
}

MERCHANT_MAP = {
    "blinkit": "Blinkit",
    "blinkit commerce private limit": "Blinkit",
    "amazon": "Amazon India",
    "amazon india": "Amazon India",
    "amazon pay": "Amazon Pay",
    "amazon pay groceries": "Amazon Pay Groceries",
    "amazon pay on delivery": "Amazon Pay on Delivery",
    "amazon pay gift card": "Amazon Pay Gift Card",
    "love local": "Love Local",
    "milan medico": "Milan Medico",
    "sai sabari chennai hot idli": "Sai Sabari Hot Idli",
    "hot idli": "Sai Sabari Hot Idli",
    "jio prepaid recharges": "Jio Prepaid",
    "sai krupa snacks": "Sai Krupa Snacks",
    "kavita mobile galler": "Kavita Mobile Gallery",
    "deepali collection": "Deepali Collection",
    "reliance retail limited": "Reliance Retail",
    "reliance retail ltd": "Reliance Retail",
    "iifl finance": "IIFL Finance",
}


# ---------------------------------------------------------------------------
# 2. PDF Bank Statement Parser (Indian Bank & compatible layouts)
# ---------------------------------------------------------------------------

def extract_statement_metadata(full_text: str) -> Dict[str, Any]:
    """Extract summary balances and metadata printed on the Indian Bank statement."""
    meta: Dict[str, Any] = {
        "period": None,
        "opening_balance": None,
        "expected_credits": None,
        "expected_debits": None,
        "expected_closing_balance": None,
    }

    period_m = re.search(r"For period:\s*([^\n]+)", full_text)
    if period_m:
        meta["period"] = period_m.group(1).strip()

    def _find_inr(label_regex: str) -> Optional[float]:
        m = re.search(label_regex + r"[^\n]*?INR\s*([\d,]+\.\d{2})", full_text, re.IGNORECASE)
        return float(m.group(1).replace(",", "")) if m else None

    meta["opening_balance"] = _find_inr(r"Opening Balance")
    meta["expected_credits"] = _find_inr(r"Total Credits")
    meta["expected_debits"] = _find_inr(r"Total Debits")
    meta["expected_closing_balance"] = _find_inr(r"Ending Balance")
    return meta


def parse_bank_statement_pdf(
    pdf_source: Union[str, Path, BinaryIO, bytes],
    section_marker: str = "ACCOUNT ACTIVITY",
) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    """
    Parse an Indian Bank account statement PDF into a validated DataFrame.
    Preserves wrapped narration lines both before and after inline INR columns.
    Returns (df_raw, metadata, skipped_blocks).
    """
    if isinstance(pdf_source, bytes):
        pdf_input: Any = io.BytesIO(pdf_source)
    else:
        pdf_input = pdf_source

    with pdfplumber.open(pdf_input) as pdf:
        page_texts = [page.extract_text() or "" for page in pdf.pages]

    full_text = "\n".join(page_texts)
    meta = extract_statement_metadata(full_text)
    meta["page_count"] = len(page_texts)

    if section_marker not in full_text:
        raise ValueError(
            f"Could not find '{section_marker}' in the PDF. "
            "Ensure you uploaded a selectable-text bank statement PDF."
        )

    activity_text = full_text.split(section_marker, 1)[1]
    lines = activity_text.splitlines()

    date_pattern = re.compile(r"^\d{2}\s+[A-Z][a-z]{2}\s+\d{4}\b")
    skip_prefixes = (
        "Date Transaction Details",
        "Ending Balance",
        "Total INR",
        "Indian Bank",
    )

    transaction_blocks: List[str] = []
    current_block: List[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith(skip_prefixes):
            continue
        if date_pattern.match(line):
            if current_block:
                transaction_blocks.append(" ".join(current_block))
            current_block = [line]
        elif current_block:
            current_block.append(line)

    if current_block:
        transaction_blocks.append(" ".join(current_block))

    currency_pattern = re.compile(r"INR\s*([\d,]+\.\d{2})")
    records = []
    skipped_blocks: List[str] = []

    for block in transaction_blocks:
        date_match = date_pattern.match(block)
        matches = list(currency_pattern.finditer(block))

        if not date_match or len(matches) < 2:
            skipped_blocks.append(block)
            continue

        txn_date = date_match.group()
        amount_match, balance_match = matches[0], matches[1]

        amount = float(amount_match.group(1).replace(",", ""))
        balance = float(balance_match.group(1).replace(",", ""))
        separator = block[amount_match.end() : balance_match.start()].strip()

        if separator == "-":
            debit, credit = amount, 0.0
        else:
            debit, credit = 0.0, amount

        desc_before = block[len(txn_date) : amount_match.start()].strip()
        desc_before = re.sub(r"\s*-\s*$", "", desc_before).strip()
        desc_after = block[balance_match.end() :].strip()
        full_description = re.sub(r"\s+", " ", f"{desc_before} {desc_after}").strip()

        records.append(
            {
                "date": txn_date,
                "description": full_description,
                "debit": debit,
                "credit": credit,
                "balance": balance,
            }
        )

    df_raw = pd.DataFrame(records)
    if df_raw.empty:
        raise ValueError("No transactions could be parsed from the uploaded PDF.")

    df_raw["date"] = pd.to_datetime(df_raw["date"], format="%d %b %Y", errors="coerce")
    for col in ["debit", "credit", "balance"]:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    return df_raw, meta, skipped_blocks


def reconcile_statement(df_raw: pd.DataFrame, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Run mathematical and row-by-row running balance reconciliation."""
    total_debits = float(df_raw["debit"].sum())
    total_credits = float(df_raw["credit"].sum())
    opening = meta.get("opening_balance")
    exp_debits = meta.get("expected_debits")
    exp_credits = meta.get("expected_credits")
    exp_closing = meta.get("expected_closing_balance")

    calc_closing = (
        round(opening + total_credits - total_debits, 2) if opening is not None else None
    )

    checks = {
        "No missing essential fields": bool(
            not df_raw[["date", "description", "debit", "credit", "balance"]].isna().any().any()
        ),
        "No negative debit/credit amounts": bool(
            (df_raw["debit"] >= 0).all() and (df_raw["credit"] >= 0).all()
        ),
        "Exactly one direction per row": bool(
            ((df_raw["debit"] > 0) ^ (df_raw["credit"] > 0)).all()
        ),
    }

    if exp_debits is not None:
        checks["Debit total matches statement"] = bool(np.isclose(total_debits, exp_debits, atol=0.01))
    if exp_credits is not None:
        checks["Credit total matches statement"] = bool(np.isclose(total_credits, exp_credits, atol=0.01))
    if calc_closing is not None and exp_closing is not None:
        checks["Closing balance matches statement"] = bool(
            np.isclose(calc_closing, exp_closing, atol=0.01)
        )

    row_mismatches = 0
    if opening is not None:
        running = float(opening)
        for _, r in df_raw.iterrows():
            running = round(running + float(r["credit"]) - float(r["debit"]), 2)
            if abs(running - float(r["balance"])) > 0.01:
                row_mismatches += 1
        checks["Row-by-row running balance matches"] = row_mismatches == 0

    return {
        "transaction_count": int(len(df_raw)),
        "total_debits": total_debits,
        "total_credits": total_credits,
        "opening_balance": opening,
        "calculated_closing": calc_closing,
        "expected_closing": exp_closing,
        "row_mismatches": row_mismatches,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


# ---------------------------------------------------------------------------
# 3. Text Normalisation, Feature Engineering & Rule Categorisation
# ---------------------------------------------------------------------------

def normalise_counterparty(description: str) -> str:
    """Extract readable counterparty/merchant name from Indian Bank UPI narration."""
    text = str(description).strip()
    if text.upper().startswith("TRAN DATE"):
        return "ATM Cash Deposit (BNA)"
    if text.upper().startswith("SMS_CHGS"):
        return "Bank SMS Charges"
    if text.upper().startswith("CREDIT INTEREST"):
        return "Bank Credit Interest"
    if text.upper().startswith("UPI RVSL"):
        return "UPI Reversal"

    parts = [p.strip() for p in text.split("/") if p.strip()]
    if len(parts) >= 2:
        candidate = parts[1]
    else:
        candidate = text
    candidate = re.sub(r"\s*[-:]\s*$", "", candidate).strip()
    return candidate


def clean_ml_text(description: str, direction: str) -> str:
    """Clean bank narration for TF-IDF by removing noisy reference IDs and branch boilerplate."""
    s = str(description).lower()
    s = re.sub(r"/branch\s*:.*", "", s)
    s = re.sub(r"/upi/\d+/", " upi ", s)
    s = re.sub(r"/xxxxx\d*", " ", s)
    s = re.sub(r"\b\d{6,}\b", " ", s)
    s = re.sub(r"^[a-z]{4}0[a-z0-9]{6}/", " ", s)
    s = re.sub(r"[^a-z0-9@.\s_-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return f"{str(direction).lower()} {s}"


def preprocess_and_engineer_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean parsed statement rows and engineer features used by ML models and analytics."""
    df = df_raw.copy().drop_duplicates().reset_index(drop=True)
    df["description"] = df["description"].astype(str).str.strip()
    df = df.dropna(subset=["date", "description", "debit", "credit", "balance"]).copy()
    df = df.loc[(df["debit"] > 0) ^ (df["credit"] > 0)].reset_index(drop=True)

    df["transaction_id"] = [f"TXN_{i + 1:04d}" for i in range(len(df))]
    df["amount"] = df["debit"] + df["credit"]
    df["transaction_direction"] = np.where(df["debit"] > 0, "Debit", "Credit")

    df["counterparty_raw"] = df["description"].apply(normalise_counterparty)
    df["merchant"] = df["counterparty_raw"].str.lower().str.strip().replace(MERCHANT_MAP)
    # Title-case unmapped merchants for cleaner UI display
    df["merchant"] = df["merchant"].apply(
        lambda m: m if m in MERCHANT_MAP.values() else str(m).title()
    )

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_period"] = df["date"].dt.to_period("M").astype(str)
    df["day_of_week"] = df["date"].dt.day_name()
    df["day_of_month"] = df["date"].dt.day
    df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)
    df["log_amount"] = np.log1p(df["amount"])
    df["merchant_frequency"] = df.groupby("merchant")["merchant"].transform("count")

    # Structural UPI / amount features (generalise across users & banks)
    desc_compact = df["description"].str.lower().str.replace(r"\s+", "", regex=True)
    merchant_qr_pat = r"okbizaxis|paytmqr|paytm\.s|@ptybl|@ptys|@yapl|@rapl|@apl|rzp@|payu|easebuzz|vyapar|pinelabs|merupi|mchupi"
    df["is_merchant_qr"] = desc_compact.str.contains(merchant_qr_pat, regex=True).astype(int)
    df["is_micro_ticket"] = ((df["transaction_direction"] == "Debit") & (df["amount"] <= 35.0)).astype(int)
    df["is_debit"] = (df["transaction_direction"] == "Debit").astype(int)

    # Direction-aware robust z-score of log_amount
    df["amount_zscore"] = 0.0
    for d in ["Debit", "Credit"]:
        mask = df["transaction_direction"] == d
        if mask.sum() > 1:
            vals = df.loc[mask, "log_amount"]
            std = float(vals.std(ddof=0))
            if std > 0:
                df.loc[mask, "amount_zscore"] = (vals - float(vals.mean())) / std

    df["ml_text"] = [
        clean_ml_text(desc, dr)
        for desc, dr in zip(df["description"], df["transaction_direction"])
    ]
    return df


def rule_based_category_and_subcategory(row: pd.Series) -> Tuple[str, str, bool]:
    """
    Deterministic high-confidence rules for clear banking events & known merchants.
    Returns (financial_category, spending_subcategory, is_high_confidence).
    """
    desc = str(row["description"]).lower()
    desc_ns = re.sub(r"\s+", "", desc)
    amt = float(row["amount"])
    direction = str(row["transaction_direction"])

    # Clear system/banking events
    if any(w in desc for w in ["credit interest", "interest credited", "interest credit", "savings interest"]):
        return "Interest Income", "Bank Interest", True

    if any(w in desc for w in ["rvsl", "refund", "reversal", "reversed"]):
        return "Refund", "Merchant Refund", True

    if direction == "Credit" and any(w in desc for w in ["bna seq", "cash deposit", "cash dep"]):
        return "Cash Deposit", "ATM Cash Deposit", True

    if direction == "Debit" and any(w in desc for w in ["cash withdrawal", "atm wdl"]):
        return "Cash Withdrawal", "ATM Cash Withdrawal", True

    if direction == "Debit" and any(w in desc for w in ["iifl finance", "emi", "loan repayment", "loan instalment"]):
        return "Financial Commitment", "Loan & EMI", True

    if direction == "Credit" and any(w in desc for w in ["salary", "payroll", "stipend", "scholarship"]):
        return "Income", "Salary / Stipend", True

    # Known recurring Indian merchants (high confidence)
    if direction == "Debit":
        if any(k in desc_ns for k in [
            "amazonpaygrocer", "blinkit", "grofers", "zepto", "instamart",
            "bigbasket", "dmart", "lovelocal", "vishwasgeneralstores", "deepbazzar"
        ]):
            return "Expense", "Groceries", True

        if any(k in desc_ns for k in [
            "zomato", "swiggy", "dominos", "mcdonald", "starbucks", "kfc",
            "hotidli", "ayushjuice", "hotchips", "saikrupasnacks", "ocakes",
            "yoobeecakes", "goodluckcorner", "maheksweets", "k3snacks",
            "chineseandkebab", "sasasnacks", "swamifoodcorner", "canteen", "cafe", "bakery"
        ]):
            return "Expense", "Food & Dining", True

        if any(k in desc_ns for k in [
            "milanmedico", "drmeenal", "apollo", "pharmeasy", "1mg", "hospital", "clinic", "medico", "pharmacy"
        ]):
            return "Expense", "Healthcare", True

        if any(k in desc_ns for k in [
            "jioprepaid", "airtel", "electricity", "bescom", "mahavitran", "broadband",
            "sms_chgs", "heenakhatoon", "inamigosfoundation", "recharge", "billdesk"
        ]):
            return "Expense", "Bills & Services", True

        if any(k in desc_ns for k in [
            "amazonindia", "amazonpay", "amazon-pod", "amazonupi", "flipkart", "myntra", "nykaa",
            "relianceretail", "deepalicollection", "lovelady", "theluxelady",
            "kavitamobile", "busybeeslogistics", "ajio", "meesho"
        ]):
            return "Expense", "Shopping", True

        if any(k in desc_ns for k in ["uber", "ola", "rapido", "irctc", "metro", "parking", "petrol", "fuel"]):
            return "Expense", "Transport & Commute", True

    # Fall back to ML or manual review
    return "Unidentified", "Unclassified", False


# ---------------------------------------------------------------------------
# 4. ML Artifact Loader & Inference Integration
# ---------------------------------------------------------------------------

def load_ml_artifacts(artifact_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load exported PaisaWise ML artifacts and configuration."""
    adir = Path(artifact_dir)
    artifacts: Dict[str, Any] = {
        "config": {},
        "category_model": None,
        "subcategory_model": None,
        "anomaly_model": None,
    }
    cfg_path = adir / "paisawise_config.json"
    if cfg_path.exists():
        with open(cfg_path, "r") as f:
            artifacts["config"] = json.load(f)

    cat_path = adir / "transaction_category_pipeline.joblib"
    if cat_path.exists():
        artifacts["category_model"] = joblib.load(cat_path)

    sub_path = adir / "spending_subcategory_pipeline.joblib"
    if sub_path.exists():
        artifacts["subcategory_model"] = joblib.load(sub_path)

    iso_path = adir / "isolation_forest.joblib"
    if iso_path.exists():
        artifacts["anomaly_model"] = joblib.load(iso_path)

    return artifacts


def predict_with_models(df: pd.DataFrame, artifacts: Dict[str, Any]) -> pd.DataFrame:
    """
    Apply deterministic banking rules + trained ML models (Financial Category,
    Spending Subcategory, and Isolation Forest Anomaly Detector) to a statement DataFrame.
    """
    out = df.copy()
    rule_res = out.apply(rule_based_category_and_subcategory, axis=1, result_type="expand")
    out["rule_category"] = rule_res[0]
    out["rule_subcategory"] = rule_res[1]
    out["rule_high_conf"] = rule_res[2]

    cat_model = artifacts.get("category_model")
    sub_model = artifacts.get("subcategory_model")
    iso_model = artifacts.get("anomaly_model")
    cfg = artifacts.get("config", {})

    # 1) Financial category prediction
    if cat_model is not None:
        cat_X = out[["ml_text", "transaction_direction", "log_amount", "is_merchant_qr", "is_micro_ticket"]]
        out["ml_financial_category"] = cat_model.predict(cat_X)
        out["financial_category"] = np.where(
            out["rule_high_conf"], out["rule_category"], out["ml_financial_category"]
        )
        out["prediction_source"] = np.where(out["rule_high_conf"], "Rule (Verified)", "ML Classifier")
    else:
        out["ml_financial_category"] = out["rule_category"]
        out["financial_category"] = out["rule_category"]
        out["prediction_source"] = "Rule Only"

    # 2) Spending subcategory prediction for Expenses
    if sub_model is not None:
        sub_X = out[["ml_text", "transaction_direction", "log_amount", "is_merchant_qr", "is_micro_ticket"]]
        ml_subs = sub_model.predict(sub_X)
        out["ml_spending_subcategory"] = ml_subs
    else:
        out["ml_spending_subcategory"] = out["rule_subcategory"]

    def _resolve_sub(r: pd.Series) -> str:
        fcat = r["financial_category"]
        if fcat == "Expense":
            return r["rule_subcategory"] if r["rule_high_conf"] else r["ml_spending_subcategory"]
        mapping = {
            "Income": "Family Allowance / Income",
            "Interest Income": "Bank Interest",
            "Transfer": "Peer / Family Transfer",
            "Cash Deposit": "ATM Cash Deposit",
            "Cash Withdrawal": "ATM Cash Withdrawal",
            "Refund": "Merchant Refund",
            "Financial Commitment": "Loan & EMI",
            "Unidentified": "Unclassified",
        }
        return mapping.get(fcat, "Other")

    out["spending_subcategory"] = out.apply(_resolve_sub, axis=1)
    out["budget_bucket"] = out["spending_subcategory"].map(SUBCATEGORY_BUCKET).fillna("Non-Expense")

    # 3) Anomaly detection via Isolation Forest
    anomaly_cols = cfg.get(
        "anomaly_features",
        ["log_amount", "merchant_frequency", "day_of_month", "is_debit", "amount_zscore"],
    )
    if iso_model is not None and all(c in out.columns for c in anomaly_cols):
        X_anom = out[anomaly_cols].fillna(0.0)
        out["anomaly_flag"] = iso_model.predict(X_anom)
        out["anomaly_score"] = iso_model.decision_function(X_anom)
        out["needs_anomaly_review"] = out["anomaly_flag"] == -1
    else:
        out["anomaly_flag"] = 1
        out["anomaly_score"] = 0.0
        out["needs_anomaly_review"] = False

    out["anomaly_reason"] = out.apply(_explain_anomaly, axis=1)
    return out


def _explain_anomaly(row: pd.Series) -> str:
    if not row.get("needs_anomaly_review", False):
        return "Normal pattern"
    reasons = []
    if float(row.get("amount_zscore", 0.0)) >= 1.8:
        reasons.append(f"Unusually high {row['transaction_direction'].lower()} amount (z={row['amount_zscore']:.2f})")
    elif float(row.get("amount_zscore", 0.0)) <= -1.8:
        reasons.append(f"Unusually small {row['transaction_direction'].lower()} amount (z={row['amount_zscore']:.2f})")
    if int(row.get("merchant_frequency", 1)) == 1:
        reasons.append("One-time / rare counterparty")
    if row.get("financial_category") in {"Financial Commitment", "Cash Deposit", "Transfer"} and float(row["amount"]) >= 5000:
        reasons.append(f"Large {row['financial_category'].lower()} event")
    if not reasons:
        reasons.append("Unusual combination of amount, frequency, and day-of-month")
    return "; ".join(reasons)


# ---------------------------------------------------------------------------
# 5. Financial Analytics Validation & Budget Calculation Engine
# ---------------------------------------------------------------------------

def compute_financial_analytics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute validated overall and monthly cash-flow analytics."""
    work = df.copy()
    income_cats = {"Income", "Interest Income"}
    expense_cats = {"Expense"}
    commitment_cats = {"Financial Commitment"}

    work["income_amount"] = np.where(
        work["financial_category"].isin(income_cats) & (work["transaction_direction"] == "Credit"),
        work["amount"],
        0.0,
    )
    work["expense_amount"] = np.where(
        work["financial_category"].isin(expense_cats) & (work["transaction_direction"] == "Debit"),
        work["amount"],
        0.0,
    )
    work["commitment_amount"] = np.where(
        work["financial_category"].isin(commitment_cats) & (work["transaction_direction"] == "Debit"),
        work["amount"],
        0.0,
    )
    work["transfer_in"] = np.where(
        work["financial_category"].isin({"Transfer", "Cash Deposit", "Refund"})
        & (work["transaction_direction"] == "Credit"),
        work["amount"],
        0.0,
    )
    work["transfer_out"] = np.where(
        work["financial_category"].isin({"Transfer", "Cash Withdrawal"})
        & (work["transaction_direction"] == "Debit"),
        work["amount"],
        0.0,
    )

    monthly = (
        work.groupby("month_period")[
            ["income_amount", "expense_amount", "commitment_amount", "transfer_in", "transfer_out"]
        ]
        .sum()
        .reset_index()
    )
    monthly["net_operating_cash_flow"] = monthly["income_amount"] - monthly["expense_amount"]
    monthly["net_total_cash_flow"] = (
        (monthly["income_amount"] + monthly["transfer_in"])
        - (monthly["expense_amount"] + monthly["commitment_amount"] + monthly["transfer_out"])
    )

    # Full-month count (exclude tiny partial trailing/leading months < 7 active days for accurate monthly avg)
    days_per_month = work.groupby("month_period")["date"].agg(lambda s: (s.max() - s.min()).days + 1)
    full_months = days_per_month[days_per_month >= 15].index.tolist()
    if not full_months:
        full_months = monthly["month_period"].tolist()

    # Exact accounting identity check
    raw_credits = float(work["credit"].sum())
    raw_debits = float(work["debit"].sum())
    categorised_credits = float(work["income_amount"].sum() + work["transfer_in"].sum())
    categorised_debits = float(
        work["expense_amount"].sum() + work["commitment_amount"].sum() + work["transfer_out"].sum()
    )
    # Include any Unidentified if present
    unid_cr = float(
        work.loc[(work["financial_category"] == "Unidentified") & (work["transaction_direction"] == "Credit"), "amount"].sum()
    )
    unid_dr = float(
        work.loc[(work["financial_category"] == "Unidentified") & (work["transaction_direction"] == "Debit"), "amount"].sum()
    )

    validation = {
        "credits_balanced": bool(np.isclose(raw_credits, categorised_credits + unid_cr, atol=0.01)),
        "debits_balanced": bool(np.isclose(raw_debits, categorised_debits + unid_dr, atol=0.01)),
        "raw_credits": raw_credits,
        "raw_debits": raw_debits,
        "verified_income": float(work["income_amount"].sum()),
        "verified_expenses": float(work["expense_amount"].sum()),
        "financial_commitments": float(work["commitment_amount"].sum()),
        "non_income_inflows": float(work["transfer_in"].sum()),
        "non_expense_outflows": float(work["transfer_out"].sum()),
        "net_operating_cash_flow": float(work["income_amount"].sum() - work["expense_amount"].sum()),
        "full_months": full_months,
        "num_full_months": len(full_months),
    }

    return {"monthly": monthly, "validation": validation, "enriched_df": work}


def compute_budget_report(
    df: pd.DataFrame,
    monthly_budgets: Dict[str, float],
    selected_month: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Budget Calculation Engine:
    Calculates actual spending, budget usage %, remaining balance, and status
    either for a specific month or averaged across full months.
    """
    expenses = df.loc[
        (df["financial_category"] == "Expense") & (df["transaction_direction"] == "Debit")
    ].copy()

    if selected_month and selected_month != "Monthly Average (Full Months)":
        sub = expenses[expenses["month_period"] == selected_month]
        divisor = 1.0
        period_label = selected_month
    else:
        days_per_month = df.groupby("month_period")["date"].agg(lambda s: (s.max() - s.min()).days + 1)
        full_months = days_per_month[days_per_month >= 15].index.tolist()
        if full_months:
            sub = expenses[expenses["month_period"].isin(full_months)]
            divisor = float(len(full_months))
        else:
            sub = expenses
            divisor = max(1.0, float(df["month_period"].nunique()))
        period_label = f"Avg across {int(divisor)} full month(s)"

    actual_by_cat = (sub.groupby("spending_subcategory")["amount"].sum() / divisor).to_dict()
    txn_counts = sub.groupby("spending_subcategory").size().to_dict()

    all_cats = list(dict.fromkeys(list(monthly_budgets.keys()) + list(actual_by_cat.keys())))
    rows = []
    for cat in all_cats:
        budget = float(monthly_budgets.get(cat, 0.0))
        spent = round(float(actual_by_cat.get(cat, 0.0)), 2)
        remaining = round(budget - spent, 2)
        usage_pct = round((spent / budget) * 100.0, 1) if budget > 0 else (100.0 if spent > 0 else 0.0)
        if budget <= 0 and spent > 0:
            status = "Unbudgeted"
        elif usage_pct > 100:
            status = "Over Budget"
        elif usage_pct >= 80:
            status = "Near Limit"
        else:
            status = "On Track"

        rows.append(
            {
                "Category": cat,
                "Bucket": SUBCATEGORY_BUCKET.get(cat, "Wants"),
                "Transactions": int(txn_counts.get(cat, 0)),
                "Actual Spend (INR)": spent,
                "Monthly Budget (INR)": budget,
                "Remaining (INR)": remaining,
                "Usage (%)": usage_pct,
                "Status": status,
            }
        )

    report_df = pd.DataFrame(rows).sort_values("Actual Spend (INR)", ascending=False).reset_index(drop=True)
    total_budget = float(report_df["Monthly Budget (INR)"].sum())
    total_spent = float(report_df["Actual Spend (INR)"].sum())
    summary = {
        "period_label": period_label,
        "total_budget": round(total_budget, 2),
        "total_spent": round(total_spent, 2),
        "total_remaining": round(total_budget - total_spent, 2),
        "overall_usage_pct": round((total_spent / total_budget) * 100.0, 1) if total_budget > 0 else 0.0,
        "over_budget_count": int((report_df["Status"] == "Over Budget").sum()),
    }
    return report_df, summary


# ---------------------------------------------------------------------------
# 6. Youth & Student Future Budget & Savings Goal Planner
# ---------------------------------------------------------------------------

def generate_future_budget_plan(
    df: pd.DataFrame,
    expected_monthly_income: float,
    savings_goal_amount: float,
    goal_months: int,
    goal_name: str = "My Savings Goal",
) -> Dict[str, Any]:
    """
    Build a practical future budget plan for youths/students:
    - Computes required monthly savings and maximum spendable budget
    - Analyses historical full-month spending by subcategory (Needs vs Wants)
    - Allocates smart cuts prioritizing discretionary 'Wants' first, then gentle trims on 'Needs'
    - Produces month-by-month projected savings trajectory and daily safe-to-spend allowance
    """
    goal_months = max(1, int(goal_months))
    required_monthly_saving = round(savings_goal_amount / goal_months, 2)
    target_monthly_spend = round(max(0.0, expected_monthly_income - required_monthly_saving), 2)
    savings_rate_pct = (
        round((required_monthly_saving / expected_monthly_income) * 100.0, 1)
        if expected_monthly_income > 0
        else 0.0
    )

    # Historical baseline from full months
    days_per_month = df.groupby("month_period")["date"].agg(lambda s: (s.max() - s.min()).days + 1)
    full_months = days_per_month[days_per_month >= 15].index.tolist()
    exp = df.loc[(df["financial_category"] == "Expense") & (df["transaction_direction"] == "Debit")]
    if full_months:
        exp_base = exp[exp["month_period"].isin(full_months)]
        divisor = float(len(full_months))
    else:
        exp_base = exp
        divisor = max(1.0, float(df["month_period"].nunique()))

    baseline_by_cat = (exp_base.groupby("spending_subcategory")["amount"].sum() / divisor).to_dict()
    for cat in EXPENSE_SUBCATEGORIES:
        baseline_by_cat.setdefault(cat, 0.0)

    current_monthly_spend = round(sum(baseline_by_cat.values()), 2)
    current_monthly_surplus = round(expected_monthly_income - current_monthly_spend, 2)
    gap_to_cut = round(max(0.0, current_monthly_spend - target_monthly_spend), 2)

    # Smart reduction algorithm:
    # Step 1: Trim discretionary Wants up to 45% first
    # Step 2: If more reduction is still needed, trim flexible Needs (Groceries, Transport) up to 20%
    # Step 3: If still infeasible, flag that income boost or longer timeline is required
    recommended = dict(baseline_by_cat)
    remaining_cut = gap_to_cut

    wants_cats = [c for c in EXPENSE_SUBCATEGORIES if SUBCATEGORY_BUCKET.get(c) == "Wants"]
    needs_cats = [c for c in EXPENSE_SUBCATEGORIES if SUBCATEGORY_BUCKET.get(c) == "Needs"]

    # Round 1: Cut Wants proportionally (max 45% per category)
    if remaining_cut > 0:
        max_wants_cut = sum(recommended[c] * 0.45 for c in wants_cats)
        if max_wants_cut > 0:
            ratio = min(1.0, remaining_cut / max_wants_cut)
            for c in wants_cats:
                cut = round(recommended[c] * 0.45 * ratio, 2)
                recommended[c] = round(recommended[c] - cut, 2)
                remaining_cut = round(max(0.0, remaining_cut - cut), 2)

    # Round 2: Gentle optimization on Needs (excluding Healthcare, max 20%)
    if remaining_cut > 0:
        flex_needs = [c for c in needs_cats if c != "Healthcare"]
        max_needs_cut = sum(recommended[c] * 0.20 for c in flex_needs)
        if max_needs_cut > 0:
            ratio = min(1.0, remaining_cut / max_needs_cut)
            for c in flex_needs:
                cut = round(recommended[c] * 0.20 * ratio, 2)
                recommended[c] = round(recommended[c] - cut, 2)
                remaining_cut = round(max(0.0, remaining_cut - cut), 2)

    # Round 3: Deeper Wants cut if needed (up to another 30% of original Wants)
    if remaining_cut > 0:
        max_extra_wants = sum(baseline_by_cat[c] * 0.30 for c in wants_cats)
        if max_extra_wants > 0:
            ratio = min(1.0, remaining_cut / max_extra_wants)
            for c in wants_cats:
                cut = round(min(recommended[c], baseline_by_cat[c] * 0.30 * ratio), 2)
                recommended[c] = round(recommended[c] - cut, 2)
                remaining_cut = round(max(0.0, remaining_cut - cut), 2)

    planned_spend = round(sum(recommended.values()), 2)
    achievable_monthly_saving = round(max(0.0, expected_monthly_income - planned_spend), 2)
    is_feasible = remaining_cut <= 1.0 and expected_monthly_income > required_monthly_saving

    if is_feasible and savings_rate_pct <= 35:
        feasibility = "Comfortable & Achievable"
    elif is_feasible:
        feasibility = "Achievable with Strict Discipline"
    else:
        feasibility = "Stretch Goal — Extend Timeline or Boost Income"

    # Build category action plan DataFrame
    plan_rows = []
    for cat in EXPENSE_SUBCATEGORIES:
        curr = round(baseline_by_cat.get(cat, 0.0), 2)
        rec = round(recommended.get(cat, 0.0), 2)
        diff = round(curr - rec, 2)
        pct_change = round((-diff / curr) * 100.0, 1) if curr > 0 else 0.0
        plan_rows.append(
            {
                "Category": cat,
                "Type": SUBCATEGORY_BUCKET.get(cat, "Wants"),
                "Current Monthly Avg (INR)": curr,
                "Recommended Budget (INR)": rec,
                "Monthly Cut / Savings (INR)": diff,
                "Change (%)": pct_change,
            }
        )
    plan_df = pd.DataFrame(plan_rows).sort_values("Current Monthly Avg (INR)", ascending=False).reset_index(drop=True)

    # 50/30/20 Comparison
    planned_needs = sum(recommended[c] for c in needs_cats)
    planned_wants = sum(recommended[c] for c in wants_cats)
    rule_50_30_20 = pd.DataFrame(
        [
            {
                "Bucket": "Needs (Essentials)",
                "50/30/20 Target (INR)": round(expected_monthly_income * 0.50, 2),
                "Your Planned (INR)": round(planned_needs, 2),
                "Planned (%)": round((planned_needs / expected_monthly_income) * 100, 1) if expected_monthly_income else 0.0,
            },
            {
                "Bucket": "Wants (Lifestyle)",
                "50/30/20 Target (INR)": round(expected_monthly_income * 0.30, 2),
                "Your Planned (INR)": round(planned_wants, 2),
                "Planned (%)": round((planned_wants / expected_monthly_income) * 100, 1) if expected_monthly_income else 0.0,
            },
            {
                "Bucket": "Savings & Goals",
                "50/30/20 Target (INR)": round(expected_monthly_income * 0.20, 2),
                "Your Planned (INR)": round(achievable_monthly_saving, 2),
                "Planned (%)": round((achievable_monthly_saving / expected_monthly_income) * 100, 1) if expected_monthly_income else 0.0,
            },
        ]
    )

    # Month-by-month cumulative savings projection
    months_idx = list(range(1, goal_months + 1))
    trajectory_df = pd.DataFrame(
        {
            "Month": [f"Month {m}" for m in months_idx],
            "Month_Num": months_idx,
            "Target Cumulative Savings (INR)": [round(required_monthly_saving * m, 2) for m in months_idx],
            "Projected Savings with Plan (INR)": [round(achievable_monthly_saving * m, 2) for m in months_idx],
            "Without Changes (Current Pace) (INR)": [round(max(0.0, current_monthly_surplus) * m, 2) for m in months_idx],
        }
    )

    months_needed_at_plan = (
        int(np.ceil(savings_goal_amount / achievable_monthly_saving))
        if achievable_monthly_saving > 0
        else None
    )

    return {
        "goal_name": goal_name,
        "expected_monthly_income": expected_monthly_income,
        "savings_goal_amount": savings_goal_amount,
        "goal_months": goal_months,
        "required_monthly_saving": required_monthly_saving,
        "target_monthly_spend": target_monthly_spend,
        "current_monthly_spend": current_monthly_spend,
        "planned_monthly_spend": planned_spend,
        "achievable_monthly_saving": achievable_monthly_saving,
        "gap_to_cut": gap_to_cut,
        "unmet_gap": remaining_cut,
        "savings_rate_pct": savings_rate_pct,
        "daily_safe_spend": round(planned_spend / 30.0, 2),
        "weekly_safe_spend": round(planned_spend / 4.33, 2),
        "feasibility": feasibility,
        "is_feasible": is_feasible,
        "months_needed_at_plan": months_needed_at_plan,
        "plan_df": plan_df,
        "rule_50_30_20": rule_50_30_20,
        "trajectory_df": trajectory_df,
    }


def compute_overall_budget_history(
    df: pd.DataFrame,
    monthly_budget: float,
    desired_monthly_spend: float,
) -> Dict[str, Any]:
    """
    Two-input Monthly Budget Engine:
    Given ONLY the user's Monthly Budget and Desired Monthly Spend, evaluates
    their complete month-by-month spending history and provides a read-only
    category spending overview (no manual per-category budget editing).
    """
    expenses = df.loc[
        (df["financial_category"] == "Expense") & (df["transaction_direction"] == "Debit")
    ].copy()

    days_per_month = df.groupby("month_period")["date"].agg(
        lambda s: int((s.max() - s.min()).days + 1)
    )
    all_months = sorted(df["month_period"].unique().tolist())
    full_months = [m for m in all_months if days_per_month.get(m, 0) >= 15]
    if not full_months:
        full_months = all_months

    monthly_spend_map = expenses.groupby("month_period")["amount"].sum().to_dict()
    monthly_txn_map = expenses.groupby("month_period").size().to_dict()

    hist_rows = []
    for m in all_months:
        spent = round(float(monthly_spend_map.get(m, 0.0)), 2)
        days_cov = int(days_per_month.get(m, 0))
        is_full = m in full_months
        diff_budget = round(monthly_budget - spent, 2)
        diff_target = round(desired_monthly_spend - spent, 2)
        usage_pct = round((spent / monthly_budget) * 100.0, 1) if monthly_budget > 0 else 0.0

        if spent > monthly_budget:
            verdict = "Over Budget"
        elif spent > desired_monthly_spend:
            verdict = "Above Target Spend"
        else:
            verdict = "Within Target & Budget"

        hist_rows.append(
            {
                "Month": m,
                "Coverage": "Full Month" if is_full else f"Partial ({days_cov}d)",
                "Transactions": int(monthly_txn_map.get(m, 0)),
                "Actual Spend (INR)": spent,
                "Monthly Budget (INR)": round(monthly_budget, 2),
                "Target Spend (INR)": round(desired_monthly_spend, 2),
                "vs Budget (INR)": diff_budget,
                "vs Target (INR)": diff_target,
                "Budget Used (%)": usage_pct,
                "Status": verdict,
            }
        )

    history_df = pd.DataFrame(hist_rows)

    full_exp = expenses[expenses["month_period"].isin(full_months)]
    divisor = max(1.0, float(len(full_months)))
    avg_monthly_spend = round(float(full_exp["amount"].sum()) / divisor, 2)
    total_spend_all = round(float(expenses["amount"].sum()), 2)

    avg_diff_budget = round(monthly_budget - avg_monthly_spend, 2)
    avg_diff_target = round(desired_monthly_spend - avg_monthly_spend, 2)
    avg_usage_pct = round((avg_monthly_spend / monthly_budget) * 100.0, 1) if monthly_budget > 0 else 0.0

    # Read-only category overview based on full-month averages
    cat_avg = (full_exp.groupby("spending_subcategory")["amount"].sum() / divisor).to_dict()
    cat_total = expenses.groupby("spending_subcategory")["amount"].sum().to_dict()
    cat_cnt = expenses.groupby("spending_subcategory").size().to_dict()

    cat_rows = []
    for cat in EXPENSE_SUBCATEGORIES:
        avg_c = round(float(cat_avg.get(cat, 0.0)), 2)
        tot_c = round(float(cat_total.get(cat, 0.0)), 2)
        share_of_budget = round((avg_c / monthly_budget) * 100.0, 1) if monthly_budget > 0 else 0.0
        share_of_spend = round((avg_c / avg_monthly_spend) * 100.0, 1) if avg_monthly_spend > 0 else 0.0
        cat_rows.append(
            {
                "Category": cat,
                "Type": SUBCATEGORY_BUCKET.get(cat, "Wants"),
                "Total Txns": int(cat_cnt.get(cat, 0)),
                "Total History Spend (INR)": tot_c,
                "Avg Monthly Spend (INR)": avg_c,
                "Share of Your Spending (%)": share_of_spend,
                "Share of Monthly Budget (%)": share_of_budget,
            }
        )

    category_overview_df = (
        pd.DataFrame(cat_rows)
        .sort_values("Avg Monthly Spend (INR)", ascending=False)
        .reset_index(drop=True)
    )

    months_over_budget = int(
        ((history_df["Coverage"] == "Full Month") & (history_df["Actual Spend (INR)"] > monthly_budget)).sum()
    )
    months_under_budget = int(
        ((history_df["Coverage"] == "Full Month") & (history_df["Actual Spend (INR)"] <= monthly_budget)).sum()
    )

    return {
        "history_df": history_df,
        "category_overview_df": category_overview_df,
        "full_months": full_months,
        "avg_monthly_spend": avg_monthly_spend,
        "total_spend_all": total_spend_all,
        "monthly_budget": round(monthly_budget, 2),
        "desired_monthly_spend": round(desired_monthly_spend, 2),
        "avg_diff_budget": avg_diff_budget,
        "avg_diff_target": avg_diff_target,
        "avg_usage_pct": avg_usage_pct,
        "is_over_budget": avg_monthly_spend > monthly_budget,
        "is_over_target": avg_monthly_spend > desired_monthly_spend,
        "months_over_budget": months_over_budget,
        "months_under_budget": months_under_budget,
    }


def generate_flexible_savings_plan(
    df: pd.DataFrame,
    expected_monthly_income: float,
    saving_amount: float,
    cadence: str = "Monthly",
    horizon_months: int = 12,
) -> Dict[str, Any]:
    """
    Flexible Youth/Student Savings Planner supporting Daily, Weekly, Monthly, or Yearly
    savings targets (without being tied to a single specific goal).
    """
    cadence_norm = cadence.strip().title()
    if cadence_norm == "Daily":
        monthly_saving_target = round(saving_amount * 30.0, 2)
    elif cadence_norm == "Weekly":
        monthly_saving_target = round(saving_amount * (52.0 / 12.0), 2)
    elif cadence_norm == "Yearly":
        monthly_saving_target = round(saving_amount / 12.0, 2)
    else:
        cadence_norm = "Monthly"
        monthly_saving_target = round(saving_amount, 2)

    horizon_months = max(1, int(horizon_months))
    total_horizon_target = round(monthly_saving_target * horizon_months, 2)

    plan = generate_future_budget_plan(
        df=df,
        expected_monthly_income=expected_monthly_income,
        savings_goal_amount=total_horizon_target,
        goal_months=horizon_months,
        goal_name=f"Flexible {cadence_norm} Savings Plan (₹{saving_amount:,.0f}/{cadence_norm.lower()})",
    )

    plan["cadence"] = cadence_norm
    plan["cadence_amount"] = round(saving_amount, 2)
    plan["equiv_daily_saving"] = round(monthly_saving_target / 30.0, 2)
    plan["equiv_weekly_saving"] = round(monthly_saving_target / (52.0 / 12.0), 2)
    plan["equiv_monthly_saving"] = monthly_saving_target
    plan["equiv_yearly_saving"] = round(monthly_saving_target * 12.0, 2)
    plan["achievable_daily_saving"] = round(plan["achievable_monthly_saving"] / 30.0, 2)
    plan["achievable_weekly_saving"] = round(plan["achievable_monthly_saving"] / (52.0 / 12.0), 2)
    plan["achievable_yearly_saving"] = round(plan["achievable_monthly_saving"] * 12.0, 2)
    return plan


# ---------------------------------------------------------------------------
# 7. Full Model Re-Training & Re-Evaluation After User Anomaly Confirmation
# ---------------------------------------------------------------------------

def build_confirm_all_pending_edits(
    df: pd.DataFrame,
    visible_edits: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Build bulk-confirmation edits across the COMPLETE active dataset (independent of UI filters).
    - Finds every transaction in `df` whose `anomaly_user_status` is 'Pending Review'
      and marks ONLY those transactions as 'Confirmed — Genuine Transaction'.
    - Does NOT modify transactions already marked as Confirmed or Suspicious.
    - Preserves any non-conflicting category/direction edits entered on visible pending cards.
    """
    edits: Dict[str, Dict[str, Any]] = {}
    visible_edits = visible_edits or {}

    pending_rows = df.loc[df["anomaly_user_status"] == "Pending Review"]
    for _, row in pending_rows.iterrows():
        tid = str(row["transaction_id"])
        vis = visible_edits.get(tid, {})
        # If the user explicitly changed a visible pending card to Suspicious, respect that choice;
        # otherwise confirm every Pending Review transaction across the full dataset.
        vis_status = vis.get("anomaly_user_status")
        if vis_status == "Suspicious — Keep Flagged":
            target_status = "Suspicious — Keep Flagged"
        else:
            target_status = "Confirmed — Genuine Transaction"

        edits[tid] = {
            "transaction_direction": vis.get("transaction_direction", str(row["transaction_direction"])),
            "financial_category": vis.get("financial_category", str(row["financial_category"])),
            "spending_subcategory": vis.get("spending_subcategory", str(row["spending_subcategory"])),
            "anomaly_user_status": target_status,
        }

    return edits


def retrain_and_reevaluate_all_models(
    df: pd.DataFrame,
    user_confirmations: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Applies the user's confirmed Debit/Credit type, Financial Category,
    Spending Subcategory, and Confirmation Status for flagged transactions,
    re-engineers all features, and re-runs the ENTIRE ML stack:
      1) Re-trains Financial Category classifier on verified/confirmed rows
      2) Re-trains Spending Subcategory classifier on verified Expense rows
      3) Re-fits & re-scores Isolation Forest anomaly detector on updated features
      4) Preserves every user-confirmed label while re-evaluating unconfirmed rows
    Returns (updated_df, rerun_summary).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.svm import LinearSVC

    out = df.copy()
    before_val = compute_financial_analytics(out)["validation"]

    confirmed_tids = set()
    for tid, edits in user_confirmations.items():
        mask = out["transaction_id"] == tid
        if not mask.any():
            continue

        new_dir = str(edits.get("transaction_direction", out.loc[mask, "transaction_direction"].iloc[0]))
        amt = float(out.loc[mask, "amount"].iloc[0])
        if new_dir == "Debit":
            out.loc[mask, "debit"] = amt
            out.loc[mask, "credit"] = 0.0
        else:
            out.loc[mask, "debit"] = 0.0
            out.loc[mask, "credit"] = amt
        out.loc[mask, "transaction_direction"] = new_dir

        new_fcat = str(edits.get("financial_category", out.loc[mask, "financial_category"].iloc[0]))
        new_sub = str(edits.get("spending_subcategory", out.loc[mask, "spending_subcategory"].iloc[0]))
        new_status = str(edits.get("anomaly_user_status", out.loc[mask, "anomaly_user_status"].iloc[0]))

        out.loc[mask, "financial_category"] = new_fcat
        out.loc[mask, "spending_subcategory"] = new_sub
        out.loc[mask, "budget_bucket"] = (
            SUBCATEGORY_BUCKET.get(new_sub, "Non-Expense") if new_fcat == "Expense" else "Non-Expense"
        )
        out.loc[mask, "anomaly_user_status"] = new_status
        out.loc[mask, "review_required"] = new_status == "Pending Review"

        if new_status != "Pending Review":
            out.loc[mask, "prediction_source"] = "User Confirmed (Anomaly Review)"
            if new_status.startswith("Confirmed"):
                confirmed_tids.add(tid)

    # 1) Re-engineer dependent numeric/text features after Debit/Credit updates
    out["amount"] = out["debit"] + out["credit"]
    out["log_amount"] = np.log1p(out["amount"])
    out["is_debit"] = (out["transaction_direction"] == "Debit").astype(int)
    out["is_micro_ticket"] = ((out["transaction_direction"] == "Debit") & (out["amount"] <= 35.0)).astype(int)
    out["merchant_frequency"] = out.groupby("merchant")["merchant"].transform("count")

    out["amount_zscore"] = 0.0
    for d in ["Debit", "Credit"]:
        dmask = out["transaction_direction"] == d
        if dmask.sum() > 1:
            vals = out.loc[dmask, "log_amount"]
            std = float(vals.std(ddof=0))
            if std > 0:
                out.loc[dmask, "amount_zscore"] = (vals - float(vals.mean())) / std

    out["ml_text"] = [
        clean_ml_text(desc, dr)
        for desc, dr in zip(out["description"], out["transaction_direction"])
    ]

    # 2) Re-train Financial Category classifier on eligible verified rows
    feat_cols = ["ml_text", "transaction_direction", "log_amount", "is_merchant_qr", "is_micro_ticket"]
    cat_cv_f1 = None
    cat_counts = out["financial_category"].value_counts()
    eligible_cats = cat_counts[cat_counts >= 5].index.tolist()
    if len(eligible_cats) >= 2:
        cat_train = out[out["financial_category"].isin(eligible_cats)]
        cat_pipe = Pipeline([
            (
                "prep",
                ColumnTransformer([
                    ("word_tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1), "ml_text"),
                    ("char_tfidf", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2), "ml_text"),
                    ("dir_ohe", OneHotEncoder(handle_unknown="ignore"), ["transaction_direction"]),
                    ("num", StandardScaler(), ["log_amount", "is_merchant_qr", "is_micro_ticket"]),
                ]),
            ),
            ("model", RandomForestClassifier(n_estimators=180, class_weight="balanced", random_state=42)),
        ])
        skf = StratifiedKFold(n_splits=min(5, int(cat_counts[eligible_cats].min())), shuffle=True, random_state=42)
        cat_cv_f1 = float(cross_val_score(cat_pipe, cat_train[feat_cols], cat_train["financial_category"], cv=skf, scoring="f1_macro").mean())
        cat_pipe.fit(cat_train[feat_cols], cat_train["financial_category"])
        out["ml_financial_category"] = cat_pipe.predict(out[feat_cols])

    # 3) Re-train Spending Subcategory classifier on Expense rows
    sub_cv_f1 = None
    exp_rows = out[out["financial_category"] == "Expense"]
    sub_counts = exp_rows["spending_subcategory"].value_counts()
    eligible_subs = sub_counts[sub_counts >= 5].index.tolist()
    if len(eligible_subs) >= 2:
        sub_train = exp_rows[exp_rows["spending_subcategory"].isin(eligible_subs)]
        sub_pipe = Pipeline([
            (
                "prep",
                ColumnTransformer([
                    ("word_tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1), "ml_text"),
                    ("char_tfidf", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2), "ml_text"),
                    ("dir_ohe", OneHotEncoder(handle_unknown="ignore"), ["transaction_direction"]),
                    ("num", StandardScaler(), ["log_amount", "is_merchant_qr", "is_micro_ticket"]),
                ]),
            ),
            ("model", LinearSVC(class_weight="balanced", random_state=42)),
        ])
        skf_s = StratifiedKFold(n_splits=min(5, int(sub_counts[eligible_subs].min())), shuffle=True, random_state=42)
        sub_cv_f1 = float(cross_val_score(sub_pipe, sub_train[feat_cols], sub_train["spending_subcategory"], cv=skf_s, scoring="f1_macro").mean())
        sub_pipe.fit(sub_train[feat_cols], sub_train["spending_subcategory"])
        out["ml_spending_subcategory"] = sub_pipe.predict(out[feat_cols])

    # 4) Re-run Isolation Forest on updated numeric/direction features
    anom_cols = ["log_amount", "merchant_frequency", "day_of_month", "is_debit", "amount_zscore"]
    if len(out) >= 20:
        iso_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("iso", IsolationForest(n_estimators=200, contamination=0.05, random_state=42)),
        ])
        X_anom = out[anom_cols].fillna(0.0)
        iso_pipe.fit(X_anom)
        out["anomaly_flag"] = iso_pipe.predict(X_anom)
        out["anomaly_score"] = iso_pipe.decision_function(X_anom)

        # Keep confirmed/suspicious transactions visible in the review history, and flag any new model anomalies
        prev_reviewed = out["anomaly_user_status"].isin([
            "Confirmed — Genuine Transaction",
            "Confirmed — Legitimate / Expected",
            "Confirmed — Reclassified",
            "Suspicious — Keep Flagged",
        ])
        out["needs_anomaly_review"] = (out["anomaly_flag"] == -1) | prev_reviewed
        # Any newly flagged transaction that wasn't reviewed yet becomes Pending Review
        newly_flagged = (out["anomaly_flag"] == -1) & (out["anomaly_user_status"] == "Not Flagged")
        out.loc[newly_flagged, "anomaly_user_status"] = "Pending Review"
        out["anomaly_reason"] = out.apply(_explain_anomaly, axis=1)

    after_val = compute_financial_analytics(out)["validation"]
    pending_remaining = int(
        (out["needs_anomaly_review"] & (out["anomaly_user_status"] == "Pending Review")).sum()
    )
    confirmed_total = int(
        out["anomaly_user_status"].str.startswith("Confirmed").sum()
    )
    suspicious_total = int(
        (out["anomaly_user_status"] == "Suspicious — Keep Flagged").sum()
    )

    summary = {
        "confirmed_in_run": len(confirmed_tids),
        "confirmed_total": confirmed_total,
        "suspicious_total": suspicious_total,
        "pending_remaining": pending_remaining,
        "before_income": float(before_val["verified_income"]),
        "after_income": float(after_val["verified_income"]),
        "before_expenses": float(before_val["verified_expenses"]),
        "after_expenses": float(after_val["verified_expenses"]),
        "cat_cv_f1": round(cat_cv_f1, 4) if cat_cv_f1 is not None else None,
        "sub_cv_f1": round(sub_cv_f1, 4) if sub_cv_f1 is not None else None,
    }
    return out, summary


# ---------------------------------------------------------------------------
# 8. Per-Statement User State Persistence (Remember Same Statement on Re-Upload)
# ---------------------------------------------------------------------------

PERSISTED_TXN_FIELDS = [
    "debit",
    "credit",
    "amount",
    "transaction_direction",
    "financial_category",
    "spending_subcategory",
    "budget_bucket",
    "review_required",
    "prediction_source",
    "anomaly_flag",
    "anomaly_score",
    "needs_anomaly_review",
    "anomaly_user_status",
    "anomaly_reason",
]


def compute_statement_fingerprint(pdf_bytes: bytes) -> str:
    """Compute a deterministic content fingerprint for an uploaded bank statement PDF."""
    return hashlib.sha256(pdf_bytes).hexdigest()[:16]


def save_statement_user_state(
    storage_dir: Union[str, Path],
    fingerprint: str,
    df: pd.DataFrame,
    source_name: str = "",
    budget_settings: Optional[Dict[str, float]] = None,
) -> Path:
    """
    Save the user's confirmed/edited transaction states and budget settings for a
    specific bank statement fingerprint so re-uploading the same PDF restores them.
    """
    sdir = Path(storage_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    state_path = sdir / f"{fingerprint}.json"

    txns_payload: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        tid = str(row["transaction_id"])
        rec: Dict[str, Any] = {}
        for col in PERSISTED_TXN_FIELDS:
            if col in df.columns:
                val = row[col]
                if isinstance(val, (np.floating, float)):
                    rec[col] = float(val)
                elif isinstance(val, (np.integer, int)) and not isinstance(val, bool):
                    rec[col] = int(val)
                elif isinstance(val, (np.bool_, bool)):
                    rec[col] = bool(val)
                else:
                    rec[col] = None if pd.isna(val) else str(val)
        txns_payload[tid] = rec

    payload = {
        "fingerprint": fingerprint,
        "source_name": source_name,
        "saved_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "transaction_count": int(len(df)),
        "budget_settings": budget_settings or {},
        "transactions": txns_payload,
    }
    with open(state_path, "w") as f:
        json.dump(payload, f, indent=2)
    return state_path


def load_statement_user_state(
    storage_dir: Union[str, Path],
    fingerprint: str,
    base_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """
    Restore saved user edits/confirmations for `fingerprint` onto a copy of `base_df`.
    Returns (restored_df, saved_meta) or (base_df.copy(), None) if no saved state exists.
    """
    state_path = Path(storage_dir) / f"{fingerprint}.json"
    if not state_path.exists():
        return base_df.copy(), None

    with open(state_path, "r") as f:
        payload = json.load(f)

    txns_saved = payload.get("transactions", {})
    out = base_df.copy()

    for tid, rec in txns_saved.items():
        mask = out["transaction_id"] == tid
        if not mask.any():
            continue
        for col, val in rec.items():
            if col in out.columns and val is not None:
                out.loc[mask, col] = val

    # Refresh derived features after restoring Debit/Credit or categories
    out["amount"] = out["debit"].astype(float) + out["credit"].astype(float)
    out["log_amount"] = np.log1p(out["amount"])
    out["is_debit"] = (out["transaction_direction"] == "Debit").astype(int)
    out["is_micro_ticket"] = ((out["transaction_direction"] == "Debit") & (out["amount"] <= 35.0)).astype(int)
    out["amount_zscore"] = 0.0
    for d in ["Debit", "Credit"]:
        dmask = out["transaction_direction"] == d
        if dmask.sum() > 1:
            vals = out.loc[dmask, "log_amount"]
            std = float(vals.std(ddof=0))
            if std > 0:
                out.loc[dmask, "amount_zscore"] = (vals - float(vals.mean())) / std
    out["ml_text"] = [
        clean_ml_text(desc, dr)
        for desc, dr in zip(out["description"], out["transaction_direction"])
    ]

    meta = {
        "saved_at": payload.get("saved_at"),
        "budget_settings": payload.get("budget_settings", {}),
        "restored_count": len(txns_saved),
    }
    return out, meta


def clear_statement_user_state(storage_dir: Union[str, Path], fingerprint: str) -> bool:
    """Remove saved user state for a given statement fingerprint."""
    state_path = Path(storage_dir) / f"{fingerprint}.json"
    if state_path.exists():
        state_path.unlink()
        return True
    return False
