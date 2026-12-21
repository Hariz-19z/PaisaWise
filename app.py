"""
PaisaWise — Youth & Student Personal Finance, ML Analytics & Future Budget Planner
Interactive Streamlit Dashboard connected to trained scikit-learn ML artifacts.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from paisawise_core import (
    EXPENSE_SUBCATEGORIES,
    SUBCATEGORY_BUCKET,
    VALID_FINANCIAL_CATEGORIES,
    build_confirm_all_pending_edits,
    clear_statement_user_state,
    compute_financial_analytics,
    compute_overall_budget_history,
    compute_statement_fingerprint,
    generate_flexible_savings_plan,
    generate_future_budget_plan,
    load_ml_artifacts,
    load_statement_user_state,
    parse_bank_statement_pdf,
    predict_with_models,
    preprocess_and_engineer_features,
    reconcile_statement,
    retrain_and_reevaluate_all_models,
    save_statement_user_state,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAVED_STATE_DIR = DATA_DIR / "saved_statements"
ARTIFACT_DIR = BASE_DIR / "paisawise_artifacts"

ALL_SUBCATEGORY_OPTIONS = EXPENSE_SUBCATEGORIES + [
    "Family Allowance",
    "Peer / Family Transfer",
    "Loan & EMI",
    "ATM Cash Deposit",
    "ATM Cash Withdrawal",
    "Merchant Refund",
    "Bank Interest",
    "Unclassified",
]

CONFIRMATION_STATUS_OPTIONS = [
    "Pending Review",
    "Confirmed — Genuine Transaction",
    "Suspicious — Keep Flagged",
]

st.set_page_config(
    page_title="PaisaWise — Youth Budget & ML Finance Planner",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, modern, dark/light compatible styling with zero-truncation colorful cards
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1280px; }

    .pw-banner {
        padding: 1.1rem 1.35rem;
        border-radius: 0.9rem;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(59, 130, 246, 0.14));
        border: 1px solid rgba(16, 185, 129, 0.35);
        margin-bottom: 1.15rem;
    }

    /* Spacious colorful summary grid — NEVER truncates rupee amounts */
    .pw-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 0.9rem;
        margin: 0.5rem 0 1.25rem 0;
    }
    .pw-kpi-card {
        border-radius: 0.85rem;
        padding: 1rem 1.15rem;
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-left: 5px solid var(--accent, #10B981);
    }
    .pw-kpi-label {
        font-size: 0.84rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        text-transform: uppercase;
        color: var(--accent, #10B981);
        margin-bottom: 0.35rem;
    }
    .pw-kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        line-height: 1.2;
        white-space: nowrap;
        margin-bottom: 0.25rem;
    }
    .pw-kpi-sub {
        font-size: 0.8rem;
        opacity: 0.78;
        line-height: 1.35;
    }

    /* Sidebar compact statement totals */
    .pw-side-card {
        border-radius: 0.75rem;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.65rem;
        background: rgba(128, 128, 128, 0.09);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-left: 4px solid var(--accent, #10B981);
    }
    .pw-side-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        color: var(--accent, #10B981);
        letter-spacing: 0.03em;
    }
    .pw-side-value {
        font-size: 1.28rem;
        font-weight: 800;
        margin-top: 0.18rem;
        white-space: nowrap;
    }

    /* Clear verdict callout banner */
    .pw-verdict {
        padding: 1rem 1.2rem;
        border-radius: 0.85rem;
        margin: 0.75rem 0 1.1rem 0;
        border-left: 5px solid var(--accent, #10B981);
        background: var(--bg, rgba(16, 185, 129, 0.12));
    }
    .pw-verdict-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .pw-verdict-body {
        font-size: 0.92rem;
        opacity: 0.92;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_inr(amount: float, decimals: int = 2) -> str:
    sign = "-" if amount < 0 else ""
    val = abs(float(amount))
    if decimals == 0:
        return f"{sign}₹{val:,.0f}"
    return f"{sign}₹{val:,.{decimals}f}"


def render_kpi_cards(cards: list[dict]) -> None:
    """Render colorful, full-width responsive KPI cards without any text truncation."""
    parts = ['<div class="pw-kpi-grid">']
    for c in cards:
        parts.append(
            f'<div class="pw-kpi-card" style="--accent:{c["color"]};">'
            f'  <div class="pw-kpi-label">{c["label"]}</div>'
            f'  <div class="pw-kpi-value">{c["value"]}</div>'
            f'  <div class="pw-kpi-sub">{c.get("sub", "")}</div>'
            f'</div>'
        )
    parts.append("</div>")
    st.markdown("\n".join(parts), unsafe_allow_html=True)


def render_sidebar_card(label: str, value: str, color: str, subtitle: str = "") -> None:
    sub_html = f'<div style="font-size:0.75rem;opacity:0.75;margin-top:0.12rem;">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="pw-side-card" style="--accent:{color};">'
        f'  <div class="pw-side-label">{label}</div>'
        f'  <div class="pw-side-value">{value}</div>'
        f'  {sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def format_month_label(ym: str) -> str:
    try:
        return pd.Period(ym, freq="M").strftime("%b %Y")
    except Exception:
        return str(ym)


@st.cache_resource
def get_artifacts():
    return load_ml_artifacts(ARTIFACT_DIR)


def ensure_confirmation_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "prediction_source" not in out.columns:
        out["prediction_source"] = "Verified (Notebook)"
    if "anomaly_reason" not in out.columns:
        out["anomaly_reason"] = out.get("anomaly_investigation_note", "Normal pattern")
    if "anomaly_user_status" not in out.columns:
        out["anomaly_user_status"] = np.where(
            out["needs_anomaly_review"], "Pending Review", "Not Flagged"
        )
    return out


def init_session_state():
    defaults = {
        "active_source_key": None,
        "active_fingerprint": None,
        "active_raw_pdf_bytes": None,
        "active_df": None,
        "active_meta": {},
        "reconciliation": None,
        "monthly_budget_total": None,
        "desired_monthly_spend": None,
        "last_reval_msg": None,
        "restored_banner_msg": None,
        "has_saved_history": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def persist_current_statement_state() -> None:
    """Persist user transaction edits, confirmations, and budget settings for the active PDF fingerprint."""
    fp = st.session_state.get("active_fingerprint")
    active_df = st.session_state.get("active_df")
    if not fp or active_df is None:
        return
    budget_cfg: dict[str, float] = {}
    mb = st.session_state.get("monthly_budget_total")
    ds = st.session_state.get("desired_monthly_spend")
    if mb is not None and mb >= 0:
        budget_cfg["monthly_budget_total"] = float(mb)
    if ds is not None and ds >= 0:
        budget_cfg["desired_monthly_spend"] = float(ds)

    save_statement_user_state(
        storage_dir=SAVED_STATE_DIR,
        fingerprint=fp,
        df=active_df,
        source_name=str(st.session_state.get("active_meta", {}).get("source", "")),
        budget_settings=budget_cfg,
    )
    st.session_state["has_saved_history"] = True


def load_uploaded_pdf_bytes(raw_bytes: bytes, file_name: str, src_key: str) -> None:
    """Parse, score, and restore any previously saved edits for an uploaded PDF statement."""
    fingerprint = compute_statement_fingerprint(raw_bytes)
    df_raw, meta, skipped = parse_bank_statement_pdf(raw_bytes)
    df_feat = preprocess_and_engineer_features(df_raw)
    df_scored = ensure_confirmation_columns(predict_with_models(df_feat, artifacts))

    # Restore saved edits/confirmations if this exact bank statement was uploaded previously
    df_final, saved_meta = load_statement_user_state(SAVED_STATE_DIR, fingerprint, df_scored)
    recon = reconcile_statement(df_final, meta)

    meta["source"] = file_name
    meta["skipped_blocks"] = len(skipped)
    meta["fingerprint"] = fingerprint

    st.session_state["active_df"] = df_final
    st.session_state["active_meta"] = meta
    st.session_state["reconciliation"] = recon
    st.session_state["active_source_key"] = src_key
    st.session_state["active_fingerprint"] = fingerprint
    st.session_state["active_raw_pdf_bytes"] = raw_bytes
    st.session_state["last_reval_msg"] = None

    if saved_meta is not None:
        b_cfg = saved_meta.get("budget_settings", {})
        st.session_state["monthly_budget_total"] = (
            float(b_cfg["monthly_budget_total"]) if b_cfg.get("monthly_budget_total") is not None else None
        )
        st.session_state["desired_monthly_spend"] = (
            float(b_cfg["desired_monthly_spend"]) if b_cfg.get("desired_monthly_spend") is not None else None
        )
        st.session_state["has_saved_history"] = True
        saved_at = saved_meta.get("saved_at") or "previously"
        st.session_state["restored_banner_msg"] = (
            f"✨ Welcome back! Restored your previously saved transaction edits, anomaly confirmations, "
            f"and budget settings for this bank statement (last saved: {saved_at})."
        )
    else:
        st.session_state["monthly_budget_total"] = None
        st.session_state["desired_monthly_spend"] = None
        st.session_state["has_saved_history"] = False
        st.session_state["restored_banner_msg"] = None


init_session_state()
artifacts = get_artifacts()

# ---------------------------------------------------------------------------
# Sidebar — Fresh Start PDF Upload & Statement Summary (ONLY when uploaded)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("💸 PaisaWise")
    st.caption("Smart Personal Finance & Future Budget Planner for Youths & Students")
    st.divider()

    uploaded_pdf = st.file_uploader(
        "Upload Bank Statement PDF",
        type=["pdf"],
        help="Fresh start every session. If you upload the same bank statement again, PaisaWise automatically restores all your saved edits & confirmations.",
    )

    if uploaded_pdf is not None:
        raw_bytes = uploaded_pdf.getvalue()
        src_key = f"pdf::{compute_statement_fingerprint(raw_bytes)}::{uploaded_pdf.name}"
        if st.session_state["active_source_key"] != src_key:
            try:
                load_uploaded_pdf_bytes(raw_bytes, uploaded_pdf.name, src_key)
                st.success(f"Loaded {len(st.session_state['active_df'])} transactions!")
            except Exception as exc:
                st.error(f"Could not parse PDF: {exc}")
    else:
        # Clear active PDF state when uploader is cleared (unless an external test explicitly seeded active_df)
        if str(st.session_state.get("active_source_key") or "").startswith("pdf::"):
            st.session_state["active_df"] = None
            st.session_state["active_meta"] = {}
            st.session_state["reconciliation"] = None
            st.session_state["active_source_key"] = None
            st.session_state["active_fingerprint"] = None
            st.session_state["active_raw_pdf_bytes"] = None
            st.session_state["last_reval_msg"] = None
            st.session_state["restored_banner_msg"] = None
            st.session_state["has_saved_history"] = False
        if st.session_state["active_df"] is None:
            st.info("Upload your bank statement PDF above to view your Total Spent, Credit, and Debit summary.")

    statement_ready = st.session_state["active_df"] is not None

    # Show Total Spent Money, Total Credit, and Total Debit ONLY when a bank statement is uploaded
    if statement_ready:
        df_side = st.session_state["active_df"]
        side_analytics = compute_financial_analytics(df_side)["validation"]
        st.divider()
        st.subheader("📑 Statement Summary")
        render_sidebar_card(
            "Total Spent Money",
            fmt_inr(side_analytics["verified_expenses"]),
            "#F97316",
            "Verified personal expenses",
        )
        render_sidebar_card(
            "Total Credit Amount",
            fmt_inr(side_analytics["raw_credits"]),
            "#10B981",
            "All incoming credits in statement",
        )
        render_sidebar_card(
            "Total Debit Amount",
            fmt_inr(side_analytics["raw_debits"]),
            "#EF4444",
            "All outgoing debits in statement",
        )

        if st.session_state.get("has_saved_history") and st.session_state.get("active_fingerprint"):
            st.caption("💾 Your edits & confirmations are remembered automatically for this PDF.")
            if st.button("🔄 Reset Saved Changes for This PDF", width="stretch"):
                fp = st.session_state["active_fingerprint"]
                clear_statement_user_state(SAVED_STATE_DIR, fp)
                raw_b = st.session_state.get("active_raw_pdf_bytes")
                src_name = st.session_state.get("active_meta", {}).get("source", "statement.pdf")
                if raw_b is not None:
                    load_uploaded_pdf_bytes(raw_b, src_name, st.session_state["active_source_key"])
                st.rerun()

    st.divider()
    st.caption("🔒 100% local & private — your statement never leaves your device.")


# Stop cleanly with a fresh-start welcome screen until a bank statement PDF is uploaded
if not statement_ready:
    st.markdown(
        """
        <div class="pw-banner">
            <h2 style="margin:0;">💸 Welcome to PaisaWise</h2>
            <p style="margin:0.45rem 0 0 0; opacity:0.92;">
                Start fresh by uploading your bank statement PDF in the left sidebar.
                PaisaWise analyses your spending, tracks your monthly budget, plans your future savings,
                and flags unusual transactions — and <strong>automatically remembers your edits and confirmations</strong>
                whenever you upload the same bank statement again.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_kpi_cards(
        [
            {
                "label": "Step 1 · Upload Statement",
                "value": "PDF Upload",
                "color": "#3B82F6",
                "sub": "Use the sidebar uploader to load your bank statement PDF privately on your device.",
            },
            {
                "label": "Step 2 · Analyse & Budget",
                "value": "Smart Insights",
                "color": "#10B981",
                "sub": "View categorical spending, set your monthly budget, and build a daily/weekly/monthly/yearly savings plan.",
            },
            {
                "label": "Step 3 · Auto-Remembered",
                "value": "Saved Locally",
                "color": "#8B5CF6",
                "sub": "Any transaction confirmations or category edits are remembered automatically when you re-upload the same PDF.",
            },
        ]
    )
    st.stop()

if st.session_state.get("restored_banner_msg"):
    st.info(st.session_state["restored_banner_msg"])

df_all: pd.DataFrame = st.session_state["active_df"].copy()
meta_info: dict = st.session_state["active_meta"]
recon_info: dict | None = st.session_state["reconciliation"]

# Header banner
period_str = meta_info.get("period") or (
    f"{df_all['date'].min().strftime('%d %b %Y')} - {df_all['date'].max().strftime('%d %b %Y')}"
)
st.markdown(
    f"""
    <div class="pw-banner">
        <h2 style="margin:0;">💸 PaisaWise — Youth & Student Budget Intelligence</h2>
        <p style="margin:0.35rem 0 0 0; opacity:0.9;">
            <strong>Active Statement:</strong> {meta_info.get('source', 'Bank Statement')} &nbsp;|&nbsp;
            <strong>Period:</strong> {period_str} &nbsp;|&nbsp;
            <strong>Transactions:</strong> {len(df_all)}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

analytics = compute_financial_analytics(df_all)
val = analytics["validation"]
monthly_df = analytics["monthly"].copy()
monthly_df["Month_Label"] = monthly_df["month_period"].apply(format_month_label)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "📊 Overview & Cash Flow",
        "🛍️ Categorical Spending",
        "🎯 Monthly Budget Tracker",
        "🚀 Future Savings Planner",
        "🔍 Anomaly Investigation",
        "✏️ Verify & Export",
    ]
)

# ===========================================================================
# TAB 1 — OVERVIEW & MONTHLY CASH FLOW (Colorful, Full-Amount, Zero Truncation)
# ===========================================================================
with tab1:
    num_full = max(1, val["num_full_months"])
    full_exp_df = df_all[
        (df_all["financial_category"] == "Expense")
        & (df_all["month_period"].isin(val["full_months"]))
    ]
    avg_monthly_spend = float(full_exp_df["amount"].sum()) / num_full
    net_flow = val["net_operating_cash_flow"]
    pending_anomalies = int(
        (df_all["needs_anomaly_review"] & (df_all["anomaly_user_status"] == "Pending Review")).sum()
    )
    total_flagged = int(df_all["needs_anomaly_review"].sum())

    st.subheader("Financial Snapshot")
    render_kpi_cards(
        [
            {
                "label": "Verified Income",
                "value": fmt_inr(val["verified_income"]),
                "color": "#10B981",
                "sub": "Allowance, salary & bank interest (excludes transfers)",
            },
            {
                "label": "Verified Expenses",
                "value": fmt_inr(val["verified_expenses"]),
                "color": "#F97316",
                "sub": "Actual consumption spending across all categories",
            },
            {
                "label": "Avg Monthly Spend",
                "value": fmt_inr(avg_monthly_spend),
                "color": "#3B82F6",
                "sub": f"Averaged over {num_full} full month(s): {', '.join(format_month_label(m) for m in val['full_months'])}",
            },
            {
                "label": "Net Operating Cash Flow",
                "value": fmt_inr(net_flow),
                "color": "#10B981" if net_flow >= 0 else "#EF4444",
                "sub": "Surplus (Income > Expenses)" if net_flow >= 0 else "Deficit (Expenses exceeded verified income)",
            },
            {
                "label": "Flagged Anomalies",
                "value": f"{total_flagged} Flagged",
                "color": "#F59E0B",
                "sub": f"{pending_anomalies} pending your review · {total_flagged - pending_anomalies} confirmed",
            },
        ]
    )

    with st.expander("✅ Financial & Statement Reconciliation Audit", expanded=False):
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("**Statement Extraction Checks**")
            if recon_info:
                for k, ok in recon_info["checks"].items():
                    st.write(f"{'✅' if ok else '❌'} {k}")
        with rc2:
            st.markdown("**Economic Flow Accounting Identity**")
            st.write(
                f"{'✅' if val['credits_balanced'] else '❌'} Raw Credits ({fmt_inr(val['raw_credits'])}) == "
                f"Verified Income ({fmt_inr(val['verified_income'])}) + Transfers/Cash/Refunds ({fmt_inr(val['non_income_inflows'])})"
            )
            st.write(
                f"{'✅' if val['debits_balanced'] else '❌'} Raw Debits ({fmt_inr(val['raw_debits'])}) == "
                f"Verified Expenses ({fmt_inr(val['verified_expenses'])}) + Loan/EMI ({fmt_inr(val['financial_commitments'])}) + Transfers Out ({fmt_inr(val['non_expense_outflows'])})"
            )
            st.caption(
                "Pass-through transfers and loan principal payments are separated from operating income & personal expenses."
            )

    # Full-width Monthly Income vs Expenses Chart (clean & spacious)
    st.subheader("Monthly Verified Income vs Expenses")
    m_melt = monthly_df.melt(
        id_vars="Month_Label",
        value_vars=["income_amount", "expense_amount", "net_operating_cash_flow"],
        var_name="Metric",
        value_name="Amount (INR)",
    )
    m_melt["Metric"] = m_melt["Metric"].map(
        {
            "income_amount": "Verified Income",
            "expense_amount": "Verified Expenses",
            "net_operating_cash_flow": "Net Cash Flow",
        }
    )
    fig_cf = px.bar(
        m_melt,
        x="Month_Label",
        y="Amount (INR)",
        color="Metric",
        barmode="group",
        text=m_melt["Amount (INR)"].apply(lambda v: fmt_inr(v, 0)),
        color_discrete_map={
            "Verified Income": "#10B981",
            "Verified Expenses": "#F97316",
            "Net Cash Flow": "#3B82F6",
        },
    )
    fig_cf.update_traces(textposition="outside", textfont_size=11)
    fig_cf.update_layout(
        height=400,
        xaxis_title="",
        yaxis_title="Amount (₹)",
        yaxis_tickprefix="₹",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_cf, width="stretch")

    # Needs vs Wants + Monthly Cash-Flow Table
    ov_l, ov_r = st.columns([1.0, 1.5])
    with ov_l:
        st.subheader("Needs vs Wants Split")
        exp_only = df_all[df_all["financial_category"] == "Expense"]
        bucket_df = (
            exp_only.groupby("budget_bucket")["amount"]
            .sum()
            .reset_index()
            .rename(columns={"budget_bucket": "Bucket", "amount": "Spend (INR)"})
        )
        fig_nw = px.pie(
            bucket_df,
            names="Bucket",
            values="Spend (INR)",
            hole=0.52,
            color="Bucket",
            color_discrete_map={"Needs": "#10B981", "Wants": "#F97316"},
        )
        fig_nw.update_traces(
            textposition="inside",
            texttemplate="%{label}<br>₹%{value:,.0f} (%{percent})",
            textfont_size=13,
        )
        fig_nw.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=15, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_nw, width="stretch")

    with ov_r:
        st.subheader("Monthly Cash-Flow Summary")
        display_monthly = monthly_df[
            [
                "Month_Label",
                "income_amount",
                "expense_amount",
                "commitment_amount",
                "transfer_in",
                "transfer_out",
                "net_operating_cash_flow",
            ]
        ].rename(
            columns={
                "Month_Label": "Month",
                "income_amount": "Income (₹)",
                "expense_amount": "Expenses (₹)",
                "commitment_amount": "Loan / EMI (₹)",
                "transfer_in": "Transfers In (₹)",
                "transfer_out": "Transfers Out (₹)",
                "net_operating_cash_flow": "Net Flow (₹)",
            }
        )
        st.dataframe(display_monthly, width="stretch", hide_index=True)


# ===========================================================================
# TAB 2 — CATEGORICAL SPENDING EXPLORER (Clean, Full-Width, Easy-to-Read Graphs)
# ===========================================================================
with tab2:
    exp_df = df_all[df_all["financial_category"] == "Expense"].copy()
    exp_df["Month_Label"] = exp_df["month_period"].apply(format_month_label)

    month_opts = ["All Months"] + sorted(exp_df["month_period"].unique().tolist())
    sel_m = st.selectbox(
        "Filter Spending Period",
        month_opts,
        index=0,
        format_func=lambda m: "All Months Combined" if m == "All Months" else format_month_label(m),
    )

    view_exp = exp_df if sel_m == "All Months" else exp_df[exp_df["month_period"] == sel_m]

    sub_agg = (
        view_exp.groupby(["spending_subcategory", "budget_bucket"])["amount"]
        .agg(Transactions="count", Total_Spend="sum", Avg_Txn="mean", Max_Txn="max")
        .sort_values("Total_Spend", ascending=False)
        .reset_index()
    )
    total_view_spend = float(sub_agg["Total_Spend"].sum())
    sub_agg["Share (%)"] = (
        (sub_agg["Total_Spend"] / total_view_spend) * 100.0 if total_view_spend > 0 else 0.0
    )

    if not sub_agg.empty:
        top_row = sub_agg.iloc[0]
        needs_total = float(sub_agg.loc[sub_agg["budget_bucket"] == "Needs", "Total_Spend"].sum())
        wants_total = float(sub_agg.loc[sub_agg["budget_bucket"] == "Wants", "Total_Spend"].sum())
        render_kpi_cards(
            [
                {
                    "label": "Total Selected Spend",
                    "value": fmt_inr(total_view_spend),
                    "color": "#3B82F6",
                    "sub": f"Across {int(sub_agg['Transactions'].sum())} expense transactions",
                },
                {
                    "label": "Highest Category",
                    "value": f"{top_row['spending_subcategory']}",
                    "color": "#F97316",
                    "sub": f"{fmt_inr(top_row['Total_Spend'])} ({top_row['Share (%)']:.1f}% of spend)",
                },
                {
                    "label": "Essential Needs",
                    "value": fmt_inr(needs_total),
                    "color": "#10B981",
                    "sub": f"{(needs_total / total_view_spend * 100):.1f}% of selected spending" if total_view_spend else "0%",
                },
                {
                    "label": "Lifestyle Wants",
                    "value": fmt_inr(wants_total),
                    "color": "#EC4899",
                    "sub": f"{(wants_total / total_view_spend * 100):.1f}% of selected spending" if total_view_spend else "0%",
                },
            ]
        )

        # Graph 1: Full-width spacious horizontal bar chart with clear outside ₹ + % labels
        st.subheader(
            f"Spending Breakdown by Category — {'All Months' if sel_m == 'All Months' else format_month_label(sel_m)}"
        )
        max_bar = float(sub_agg["Total_Spend"].max()) if len(sub_agg) else 1000.0
        sub_agg["Bar_Label"] = sub_agg.apply(
            lambda r: f"₹{r['Total_Spend']:,.0f}  ({r['Share (%)']:.1f}%)", axis=1
        )
        fig_cat = px.bar(
            sub_agg,
            x="Total_Spend",
            y="spending_subcategory",
            color="budget_bucket",
            orientation="h",
            text="Bar_Label",
            color_discrete_map={"Needs": "#10B981", "Wants": "#F97316"},
            labels={
                "Total_Spend": "Total Spend (₹)",
                "spending_subcategory": "",
                "budget_bucket": "Spending Type",
            },
        )
        fig_cat.update_traces(
            textposition="outside",
            textfont_size=13,
            cliponaxis=False,
        )
        fig_cat.update_layout(
            height=420,
            yaxis=dict(categoryorder="total ascending", tickfont=dict(size=13)),
            xaxis=dict(
                range=[0, max_bar * 1.32],
                tickprefix="₹",
                tickfont=dict(size=12),
                showgrid=True,
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, title=""),
            margin=dict(l=15, r=30, t=35, b=20),
        )
        st.plotly_chart(fig_cat, width="stretch")

        # Graph 2: Full-width Monthly Trend by Category (clean horizontal legend above plot)
        st.subheader("Month-by-Month Categorical Spending Comparison")
        trend_df = (
            exp_df.groupby(["month_period", "Month_Label", "spending_subcategory"])["amount"]
            .sum()
            .reset_index()
            .sort_values("month_period")
        )
        fig_trend = px.bar(
            trend_df,
            x="Month_Label",
            y="amount",
            color="spending_subcategory",
            barmode="stack",
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={
                "Month_Label": "",
                "amount": "Expense (₹)",
                "spending_subcategory": "Category",
            },
        )
        # Add clean monthly total annotation above each stacked bar
        month_totals = trend_df.groupby("Month_Label", sort=False)["amount"].sum()
        for m_lbl, m_tot in month_totals.items():
            fig_trend.add_annotation(
                x=m_lbl,
                y=m_tot,
                text=f"<b>₹{m_tot:,.0f}</b>",
                showarrow=False,
                yshift=12,
                font=dict(size=13),
            )
        fig_trend.update_layout(
            height=430,
            yaxis=dict(
                tickprefix="₹",
                range=[0, float(month_totals.max()) * 1.18] if len(month_totals) else None,
            ),
            xaxis=dict(tickfont=dict(size=13)),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
            margin=dict(l=15, r=15, t=55, b=20),
        )
        st.plotly_chart(fig_trend, width="stretch")

        st.subheader("Category Summary Table")
        st.dataframe(
            sub_agg[
                [
                    "spending_subcategory",
                    "budget_bucket",
                    "Transactions",
                    "Total_Spend",
                    "Share (%)",
                    "Avg_Txn",
                    "Max_Txn",
                ]
            ].rename(
                columns={
                    "spending_subcategory": "Category",
                    "budget_bucket": "Type",
                    "Total_Spend": "Total Spend (₹)",
                    "Avg_Txn": "Avg per Txn (₹)",
                    "Max_Txn": "Largest Txn (₹)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Inspect Transactions in Any Category")
        drill_cat = st.selectbox("Select Category to View Details", sub_agg["spending_subcategory"].tolist())
        drill_rows = view_exp[view_exp["spending_subcategory"] == drill_cat].sort_values(
            "amount", ascending=False
        )
        st.dataframe(
            drill_rows[
                ["transaction_id", "date", "merchant", "amount", "day_of_week", "prediction_source"]
            ].rename(
                columns={
                    "transaction_id": "ID",
                    "date": "Date",
                    "merchant": "Merchant",
                    "amount": "Amount (₹)",
                    "day_of_week": "Day",
                    "prediction_source": "Classified By",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No verified expense transactions found for the selected period.")


# ===========================================================================
# TAB 3 — MONTHLY BUDGET TRACKER (2 Empty User Inputs + Full History + Read-Only Overview)
# ===========================================================================
with tab3:
    st.subheader("🎯 Your Simple Monthly Budget Tracker")
    st.caption(
        "Enter your monthly budget and how much you want to spend monthly. "
        "PaisaWise checks your full spending history and tells you clearly whether you stayed within budget or overspent."
    )

    # ONLY TWO inputs — empty by default so the user decides their own numbers!
    in1, in2 = st.columns(2)
    with in1:
        user_monthly_budget = st.number_input(
            "1️⃣ Enter Your Monthly Budget (₹)",
            min_value=None,
            max_value=None,
            step=500.0,
            value=st.session_state["monthly_budget_total"],
            placeholder="Enter your monthly budget (₹)",
            help="The total maximum money you allocate for monthly expenses.",
            key="budget_monthly_input",
        )
    with in2:
        user_desired_spend = st.number_input(
            "2️⃣ Money You Want to Spend Monthly (Target Spend, ₹)",
            min_value=None,
            max_value=None,
            step=500.0,
            value=st.session_state["desired_monthly_spend"],
            placeholder="Enter your desired monthly spend (₹)",
            help="Your personal comfort spending limit each month (keeping the rest as savings/buffer).",
            key="budget_target_input",
        )

    has_negative_budget = (
        (user_monthly_budget is not None and user_monthly_budget < 0)
        or (user_desired_spend is not None and user_desired_spend < 0)
    )

    if has_negative_budget:
        st.warning("⚠️ Negative amount entered. Please enter 0 or a positive amount for your budget and target spend.")
    elif user_monthly_budget is not None or user_desired_spend is not None:
        budget_changed = (
            user_monthly_budget != st.session_state["monthly_budget_total"]
            or user_desired_spend != st.session_state["desired_monthly_spend"]
        )
        st.session_state["monthly_budget_total"] = user_monthly_budget
        st.session_state["desired_monthly_spend"] = user_desired_spend
        if budget_changed:
            persist_current_statement_state()

        eff_budget = float(user_monthly_budget) if user_monthly_budget is not None else 0.0
        eff_target = float(user_desired_spend) if user_desired_spend is not None else eff_budget

        bud = compute_overall_budget_history(
            df_all,
            monthly_budget=eff_budget,
            desired_monthly_spend=eff_target,
        )

        # Show verdict banner when budget > 0 (if 0, stay quiet — no error or reminder)
        if eff_budget > 0:
            if bud["is_over_budget"]:
                over_amt = abs(bud["avg_diff_budget"])
                st.markdown(
                    f"""
                    <div class="pw-verdict" style="--accent:#EF4444; --bg:rgba(239,68,68,0.14);">
                        <div class="pw-verdict-title">🚨 You Have Spent MORE Than Your Monthly Budget</div>
                        <div class="pw-verdict-body">
                            Your average full-month spending is <strong>{fmt_inr(bud['avg_monthly_spend'])}</strong>, which is
                            <strong>{fmt_inr(over_amt)} ABOVE</strong> your monthly budget of <strong>{fmt_inr(eff_budget)}</strong>
                            ({bud['avg_usage_pct']:.1f}% used) and <strong>{fmt_inr(abs(bud['avg_diff_target']))}</strong>
                            {'above' if bud['is_over_target'] else 'below'} your desired monthly spend of <strong>{fmt_inr(eff_target)}</strong>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif bud["is_over_target"]:
                under_amt = bud["avg_diff_budget"]
                above_tgt = abs(bud["avg_diff_target"])
                st.markdown(
                    f"""
                    <div class="pw-verdict" style="--accent:#F59E0B; --bg:rgba(245,158,11,0.14);">
                        <div class="pw-verdict-title">⚠️ Within Your Budget, But Slightly Above Your Target Spend</div>
                        <div class="pw-verdict-body">
                            Your average full-month spending is <strong>{fmt_inr(bud['avg_monthly_spend'])}</strong> —
                            <strong>{fmt_inr(under_amt)} LESS</strong> than your {fmt_inr(eff_budget)} budget,
                            but <strong>{fmt_inr(above_tgt)} MORE</strong> than your desired spend of {fmt_inr(eff_target)}.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                saved_amt = bud["avg_diff_budget"]
                st.markdown(
                    f"""
                    <div class="pw-verdict" style="--accent:#10B981; --bg:rgba(16,185,129,0.14);">
                        <div class="pw-verdict-title">✅ Great Job! You Have Spent LESS Than Your Budget & Target</div>
                        <div class="pw-verdict-body">
                            Your average full-month spending is <strong>{fmt_inr(bud['avg_monthly_spend'])}</strong> —
                            <strong>{fmt_inr(saved_amt)} UNDER</strong> your monthly budget ({bud['avg_usage_pct']:.1f}% used)
                            and <strong>{fmt_inr(bud['avg_diff_target'])} UNDER</strong> your desired monthly spend!
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        render_kpi_cards(
            [
                {
                    "label": "Your Monthly Budget",
                    "value": fmt_inr(eff_budget),
                    "color": "#3B82F6",
                    "sub": f"Desired monthly spend: {fmt_inr(eff_target)}",
                },
                {
                    "label": "Avg Monthly Spend",
                    "value": fmt_inr(bud["avg_monthly_spend"]),
                    "color": "#EF4444" if (eff_budget > 0 and bud["is_over_budget"]) else "#10B981",
                    "sub": f"{bud['avg_usage_pct']:.1f}% of your monthly budget used" if eff_budget > 0 else "Full-month average",
                },
                {
                    "label": "Budget Balance (Avg/Mo)",
                    "value": fmt_inr(bud["avg_diff_budget"]),
                    "color": "#10B981" if bud["avg_diff_budget"] >= 0 else "#EF4444",
                    "sub": "Remaining under budget" if bud["avg_diff_budget"] >= 0 else "Overspent beyond budget",
                },
                {
                    "label": "Full-Month Track Record",
                    "value": f"{bud['months_under_budget']} Under · {bud['months_over_budget']} Over",
                    "color": "#8B5CF6",
                    "sub": f"Total history spend: {fmt_inr(bud['total_spend_all'])}",
                },
            ]
        )

        # Full-width Month-by-Month Spending History vs Budget & Target Spend Chart
        st.subheader("Full Month-by-Month Spending History vs Your Budget")
        hist_df = bud["history_df"].copy()
        hist_df["Month_Label"] = hist_df["Month"].apply(format_month_label)
        hist_colors = {
            "Within Target & Budget": "#10B981",
            "Above Target Spend": "#F59E0B",
            "Over Budget": "#EF4444",
        }
        max_y = max(
            float(hist_df["Actual Spend (INR)"].max()) if len(hist_df) else 0.0,
            eff_budget,
            eff_target,
            1.0,
        )
        fig_hist = px.bar(
            hist_df,
            x="Month_Label",
            y="Actual Spend (INR)",
            color="Status",
            text=hist_df["Actual Spend (INR)"].apply(lambda v: f"₹{v:,.0f}"),
            color_discrete_map=hist_colors,
            hover_data=["Coverage", "Transactions", "vs Budget (INR)", "vs Target (INR)", "Budget Used (%)"],
        )
        fig_hist.update_traces(textposition="outside", textfont_size=13)
        if eff_budget > 0:
            fig_hist.add_hline(
                y=eff_budget,
                line_dash="dash",
                line_color="#EF4444",
                line_width=2.5,
                annotation_text=f"Monthly Budget: ₹{eff_budget:,.0f}",
                annotation_position="top right",
            )
        if eff_target > 0:
            fig_hist.add_hline(
                y=eff_target,
                line_dash="dot",
                line_color="#10B981",
                line_width=2.2,
                annotation_text=f"Target Spend: ₹{eff_target:,.0f}",
                annotation_position="bottom right",
            )
        fig_hist.update_layout(
            height=410,
            xaxis_title="",
            yaxis_title="Actual Monthly Spend (₹)",
            yaxis=dict(tickprefix="₹", range=[0, max_y * 1.25]),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, title=""),
            margin=dict(l=15, r=15, t=40, b=20),
        )
        st.plotly_chart(fig_hist, width="stretch")

        st.subheader("Complete Spending History Table")
        st.dataframe(
            hist_df[
                [
                    "Month_Label",
                    "Coverage",
                    "Transactions",
                    "Actual Spend (INR)",
                    "Monthly Budget (INR)",
                    "vs Budget (INR)",
                    "vs Target (INR)",
                    "Budget Used (%)",
                    "Status",
                ]
            ].rename(
                columns={
                    "Month_Label": "Month",
                    "Actual Spend (INR)": "Actual Spend (₹)",
                    "Monthly Budget (INR)": "Your Budget (₹)",
                    "vs Budget (INR)": "Budget Balance (₹)",
                    "vs Target (INR)": "Target Balance (₹)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        # Read-Only Category Overview (no editable category boxes!)
        st.subheader("Where Your Monthly Budget Went (Read-Only Category Overview)")
        st.caption(
            "Automatic breakdown of your historical spending across categories — no manual category setup needed."
        )
        st.dataframe(
            bud["category_overview_df"].rename(
                columns={
                    "Total History Spend (INR)": "Total Spend (₹)",
                    "Avg Monthly Spend (INR)": "Avg Monthly Spend (₹)",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        # Both inputs are empty: show historical spending cleanly with zero errors or reminders
        bud_preview = compute_overall_budget_history(df_all, monthly_budget=0.0, desired_monthly_spend=0.0)
        hist_preview = bud_preview["history_df"].copy()
        hist_preview["Month_Label"] = hist_preview["Month"].apply(format_month_label)
        st.subheader("Your Historical Monthly Spending")
        fig_prev = px.bar(
            hist_preview,
            x="Month_Label",
            y="Actual Spend (INR)",
            text=hist_preview["Actual Spend (INR)"].apply(lambda v: f"₹{v:,.0f}"),
            color_discrete_sequence=["#3B82F6"],
        )
        fig_prev.update_traces(textposition="outside", textfont_size=13)
        max_p = max(float(hist_preview["Actual Spend (INR)"].max()) if len(hist_preview) else 0.0, 1.0)
        fig_prev.update_layout(
            height=360,
            xaxis_title="",
            yaxis_title="Actual Monthly Spend (₹)",
            yaxis=dict(tickprefix="₹", range=[0, max_p * 1.22]),
            margin=dict(l=15, r=15, t=25, b=20),
        )
        st.plotly_chart(fig_prev, width="stretch")

        st.subheader("Category Spending Overview (Read-Only)")
        st.dataframe(
            bud_preview["category_overview_df"][
                ["Category", "Type", "Total Txns", "Total History Spend (INR)", "Avg Monthly Spend (INR)", "Share of Your Spending (%)"]
            ].rename(
                columns={
                    "Total History Spend (INR)": "Total Spend (₹)",
                    "Avg Monthly Spend (INR)": "Avg Monthly Spend (₹)",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 4 — FUTURE BUDGET & SAVINGS PLANNER (Empty Defaults, Flexible Cadence + Goal Mode)
# ===========================================================================
with tab4:
    st.subheader("🚀 Future Budget & Savings Planner")
    st.caption(
        "Save flexibly every Day, Week, Month, or Year — OR plan for a specific student goal. "
        "PaisaWise analyses your real spending and builds a practical category-by-category plan."
    )

    planner_mode = st.radio(
        "Choose Planning Style",
        [
            "✨ Flexible Savings Plan (Daily / Weekly / Monthly / Yearly)",
            "🎯 Specific Goal Savings Plan (Laptop, Trip, Emergency Fund...)",
        ],
        horizontal=True,
    )

    plan = None
    has_negative_plan_input = False
    has_positive_saving_target = False
    goal_target_line = 0.0
    goal_horizon_lbl = ""

    if planner_mode.startswith("✨"):
        f1, f2, f3, f4 = st.columns(4)
        exp_income = f1.number_input(
            "Expected Monthly Income / Allowance (₹)",
            min_value=None,
            max_value=None,
            step=500.0,
            value=None,
            placeholder="Enter monthly income (₹)",
            key="flex_income",
        )
        cadence = f2.selectbox(
            "Choose Savings Frequency",
            ["Daily", "Weekly", "Monthly", "Yearly"],
            index=2,
        )
        step_val = {"Daily": 10.0, "Weekly": 50.0, "Monthly": 250.0, "Yearly": 1000.0}[cadence]
        save_amt = f3.number_input(
            f"Amount You Want to Save ({cadence}, ₹)",
            min_value=None,
            max_value=None,
            step=step_val,
            value=None,
            placeholder=f"Enter {cadence.lower()} saving (₹)",
            key=f"flex_save_{cadence}",
        )
        horizon_months = f4.slider("Projection Horizon (Months)", min_value=3, max_value=36, value=12)

        has_negative_plan_input = (
            (exp_income is not None and exp_income < 0)
            or (save_amt is not None and save_amt < 0)
        )

        if has_negative_plan_input:
            st.warning("⚠️ Negative amount entered. Please enter 0 or a positive amount for income and savings.")
        elif exp_income is not None or save_amt is not None:
            eff_inc = float(exp_income) if exp_income is not None else 0.0
            eff_save = float(save_amt) if save_amt is not None else 0.0
            has_positive_saving_target = eff_save > 0

            plan = generate_flexible_savings_plan(
                df=df_all,
                expected_monthly_income=eff_inc,
                saving_amount=eff_save,
                cadence=cadence,
                horizon_months=horizon_months,
            )

            st.markdown("#### Your Equivalent Savings Target Across Timeframes")
            render_kpi_cards(
                [
                    {
                        "label": "Daily Savings Target",
                        "value": fmt_inr(plan["equiv_daily_saving"]),
                        "color": "#10B981",
                        "sub": f"Achievable with plan: {fmt_inr(plan['achievable_daily_saving'])}/day",
                    },
                    {
                        "label": "Weekly Savings Target",
                        "value": fmt_inr(plan["equiv_weekly_saving"]),
                        "color": "#3B82F6",
                        "sub": f"Achievable with plan: {fmt_inr(plan['achievable_weekly_saving'])}/week",
                    },
                    {
                        "label": "Monthly Savings Target",
                        "value": fmt_inr(plan["equiv_monthly_saving"]),
                        "color": "#8B5CF6",
                        "sub": f"{plan['savings_rate_pct']:.1f}% of your monthly income",
                    },
                    {
                        "label": "Yearly Savings Total",
                        "value": fmt_inr(plan["equiv_yearly_saving"]),
                        "color": "#F59E0B",
                        "sub": f"In 12 months with plan: {fmt_inr(plan['achievable_yearly_saving'])}",
                    },
                ]
            )
            goal_target_line = plan["savings_goal_amount"]
            goal_horizon_lbl = f"{horizon_months}-Month Target: {fmt_inr(goal_target_line, 0)}"
    else:
        presets = {
            "✏️ Enter Your Own Goal": ("", None, None, 6),
            "💻 New Laptop / Phone (₹24,000 in 8 months)": ("New Laptop / Phone", 16000.0, 24000.0, 8),
            "✈️ College Trip / Vacation (₹12,000 in 4 months)": ("College Trip", 15000.0, 12000.0, 4),
            "🛡️ Student Emergency Fund (₹18,000 in 6 months)": ("Emergency Fund", 16000.0, 18000.0, 6),
            "🎓 Certification / Exam Prep (₹10,000 in 5 months)": ("Certification Course", 14000.0, 10000.0, 5),
        }
        chosen_preset = st.selectbox("Quick Student Goal Preset (Optional)", list(presets.keys()), index=0)
        def_name, def_inc, def_goal, def_months = presets[chosen_preset]

        g1, g2, g3, g4 = st.columns(4)
        goal_name = g1.text_input("Goal Name", value=def_name, placeholder="e.g. Laptop, Trip, Savings")
        exp_income = g2.number_input(
            "Expected Monthly Income (₹)",
            min_value=None,
            max_value=None,
            step=500.0,
            value=def_inc,
            placeholder="Enter monthly income (₹)",
            key=f"goal_income_{chosen_preset}",
        )
        goal_amt = g3.number_input(
            "Target Savings Amount (₹)",
            min_value=None,
            max_value=None,
            step=500.0,
            value=def_goal,
            placeholder="Enter target amount (₹)",
            key=f"goal_amt_{chosen_preset}",
        )
        goal_months = g4.slider("Target Timeline (Months)", min_value=1, max_value=36, value=def_months)

        has_negative_plan_input = (
            (exp_income is not None and exp_income < 0)
            or (goal_amt is not None and goal_amt < 0)
        )

        if has_negative_plan_input:
            st.warning("⚠️ Negative amount entered. Please enter 0 or a positive amount for income and target savings.")
        elif exp_income is not None or goal_amt is not None:
            eff_inc = float(exp_income) if exp_income is not None else 0.0
            eff_goal = float(goal_amt) if goal_amt is not None else 0.0
            has_positive_saving_target = eff_goal > 0

            plan = generate_future_budget_plan(
                df=df_all,
                expected_monthly_income=eff_inc,
                savings_goal_amount=eff_goal,
                goal_months=goal_months,
                goal_name=goal_name or "My Savings Goal",
            )
            goal_target_line = eff_goal
            goal_horizon_lbl = f"Goal: {fmt_inr(eff_goal, 0)}"

    if plan is not None and not has_negative_plan_input:
        # Show feasibility callout only when user entered a positive saving target (never warn/remind on 0)
        if has_positive_saving_target:
            if plan["is_feasible"]:
                st.success(
                    f"**Plan Status: {plan['feasibility']}** — Keep monthly spending under "
                    f"**{fmt_inr(plan['planned_monthly_spend'])}** ({fmt_inr(plan['daily_safe_spend'])}/day) "
                    f"to save **{fmt_inr(plan['achievable_monthly_saving'])}/month**!"
                )
            else:
                extra = (
                    f" At your maximum realistic monthly saving of {fmt_inr(plan['achievable_monthly_saving'])}/month, "
                    f"you will reach this total in ~**{plan['months_needed_at_plan']} months**."
                    if plan["months_needed_at_plan"]
                    else " Consider lowering the saving rate or adding a side income source."
                )
                st.warning(
                    f"**Plan Status: {plan['feasibility']}** — Shortfall of {fmt_inr(plan['unmet_gap'])}/month.{extra}"
                )

        render_kpi_cards(
            [
                {
                    "label": "Current Avg Monthly Spend",
                    "value": fmt_inr(plan["current_monthly_spend"]),
                    "color": "#F97316",
                    "sub": "Based on your statement history",
                },
                {
                    "label": "Planned Monthly Spend",
                    "value": fmt_inr(plan["planned_monthly_spend"]),
                    "color": "#10B981",
                    "sub": f"Suggested cut: {fmt_inr(plan['gap_to_cut'])}/month",
                },
                {
                    "label": "Daily Safe-to-Spend",
                    "value": f"{fmt_inr(plan['daily_safe_spend'])}/day",
                    "color": "#3B82F6",
                    "sub": f"Weekly allowance: {fmt_inr(plan['weekly_safe_spend'])}/week",
                },
                {
                    "label": "Projected Monthly Saving",
                    "value": fmt_inr(plan["achievable_monthly_saving"]),
                    "color": "#8B5CF6",
                    "sub": f"Target: {fmt_inr(plan['required_monthly_saving'])}/month",
                },
            ]
        )

        p_left, p_right = st.columns([1.3, 1.0])
        with p_left:
            st.subheader("Projected Cumulative Savings Growth")
            traj = plan["trajectory_df"]
            fig_traj = go.Figure()
            fig_traj.add_trace(
                go.Scatter(
                    x=traj["Month"],
                    y=traj["Projected Savings with Plan (INR)"],
                    mode="lines+markers",
                    name="With PaisaWise Plan",
                    line=dict(color="#10B981", width=3),
                )
            )
            fig_traj.add_trace(
                go.Scatter(
                    x=traj["Month"],
                    y=traj["Without Changes (Current Pace) (INR)"],
                    mode="lines+markers",
                    name="Current Pace (No Changes)",
                    line=dict(color="#F97316", width=2, dash="dash"),
                )
            )
            if goal_target_line > 0:
                fig_traj.add_hline(
                    y=goal_target_line,
                    line_dash="dot",
                    line_color="#3B82F6",
                    annotation_text=goal_horizon_lbl,
                )
            fig_traj.update_layout(
                height=360,
                yaxis_title="Cumulative Savings (₹)",
                yaxis_tickprefix="₹",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(l=15, r=15, t=35, b=15),
            )
            st.plotly_chart(fig_traj, width="stretch")

        with p_right:
            st.subheader("50 / 30 / 20 Student Rule")
            r50 = plan["rule_50_30_20"]
            fig_50 = px.bar(
                r50.melt(
                    id_vars="Bucket",
                    value_vars=["50/30/20 Target (INR)", "Your Planned (INR)"],
                    var_name="View",
                    value_name="INR",
                ),
                x="Bucket",
                y="INR",
                color="View",
                barmode="group",
                color_discrete_map={"50/30/20 Target (INR)": "#93C5FD", "Your Planned (INR)": "#10B981"},
            )
            fig_50.update_layout(
                height=360,
                yaxis_tickprefix="₹",
                yaxis_title="Monthly (₹)",
                xaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
                margin=dict(l=15, r=15, t=35, b=15),
            )
            st.plotly_chart(fig_50, width="stretch")

        st.subheader("Recommended Category-by-Category Budget Adjustments")
        st.dataframe(
            plan["plan_df"].rename(
                columns={
                    "Current Monthly Avg (INR)": "Current Avg (₹)",
                    "Recommended Budget (INR)": "Planned Limit (₹)",
                    "Monthly Cut / Savings (INR)": "Monthly Saving (₹)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        if st.session_state.get("budget_apply_msg"):
            st.success(st.session_state.pop("budget_apply_msg"))

        if st.button("🎯 Apply This Planned Monthly Spend to My Budget Tracker", type="primary"):
            new_b = max(0.0, float(round(plan["expected_monthly_income"] - plan["required_monthly_saving"], 0)))
            new_t = max(0.0, float(round(plan["planned_monthly_spend"], 0)))
            st.session_state["monthly_budget_total"] = new_b
            st.session_state["desired_monthly_spend"] = new_t
            st.session_state.pop("budget_monthly_input", None)
            st.session_state.pop("budget_target_input", None)
            persist_current_statement_state()
            st.session_state["budget_apply_msg"] = (
                f"Updated your Monthly Budget Tracker! Target monthly spend is now {fmt_inr(new_t)}."
            )
            st.rerun()


# ===========================================================================
# TAB 5 — ANOMALY INVESTIGATION & INTERACTIVE CARD CONFIRMATION + FULL MODEL RE-RUN
# ===========================================================================
with tab5:
    st.subheader("🔍 Anomaly Investigation & Transaction Confirmation")
    st.caption(
        "Review each transaction flagged as unusual by Isolation Forest. For every flagged item, choose its exact "
        "**Credit / Debit type**, **Financial Category**, **Spending Category**, and **Confirmation Decision**, "
        "then click **Confirm & Re-Run Whole ML Model** to retrain and re-evaluate the entire dashboard."
    )

    if st.session_state.get("last_reval_msg"):
        st.success(st.session_state["last_reval_msg"])

    flagged_df = df_all[df_all["needs_anomaly_review"]].sort_values("anomaly_score").copy()
    pending_cnt = int((flagged_df["anomaly_user_status"] == "Pending Review").sum())
    confirmed_cnt = int(flagged_df["anomaly_user_status"].str.startswith("Confirmed").sum())
    suspicious_cnt = int((flagged_df["anomaly_user_status"] == "Suspicious — Keep Flagged").sum())

    render_kpi_cards(
        [
            {
                "label": "Flagged Transactions",
                "value": f"{len(flagged_df)} of {len(df_all)}",
                "color": "#F59E0B",
                "sub": "Detected as statistically unusual by Isolation Forest",
            },
            {
                "label": "Pending Confirmation",
                "value": f"{pending_cnt} Pending",
                "color": "#EF4444" if pending_cnt > 0 else "#10B981",
                "sub": "Choose type & category below, then re-run model",
            },
            {
                "label": "Confirmed by You",
                "value": f"{confirmed_cnt} Confirmed",
                "color": "#10B981",
                "sub": f"{suspicious_cnt} kept flagged as suspicious",
            },
            {
                "label": "Largest Flagged Amount",
                "value": fmt_inr(flagged_df["amount"].max()) if len(flagged_df) else "₹0.00",
                "color": "#8B5CF6",
                "sub": "Highest single unusual transaction",
            },
        ]
    )

    # Interactive Timeline Scatter Plot
    fig_anom = px.scatter(
        df_all,
        x="date",
        y="amount",
        color=df_all["needs_anomaly_review"].map({True: "Flagged Unusual", False: "Normal Transaction"}),
        hover_data=["transaction_id", "merchant", "transaction_direction", "financial_category", "spending_subcategory", "amount_zscore"],
        color_discrete_map={"Flagged Unusual": "#EF4444", "Normal Transaction": "#3B82F6"},
        log_y=True,
        title="Transaction Timeline — Normal vs Flagged Unusual Transactions (Log Scale)",
    )
    fig_anom.update_layout(
        height=350,
        xaxis_title="",
        yaxis_title="Amount (₹, log scale)",
        yaxis_tickprefix="₹",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
        margin=dict(l=15, r=15, t=45, b=15),
    )
    st.plotly_chart(fig_anom, width="stretch")

    if not flagged_df.empty:
        st.subheader("Confirm Each Flagged Transaction")
        filter_view = st.radio(
            "Filter Flagged Cards",
            ["All Flagged", "Pending Review Only", "Confirmed Only", "Suspicious Only"],
            horizontal=True,
            key="anom_card_filter",
        )

        if filter_view == "Pending Review Only":
            display_flagged = flagged_df[flagged_df["anomaly_user_status"] == "Pending Review"]
        elif filter_view == "Confirmed Only":
            display_flagged = flagged_df[flagged_df["anomaly_user_status"].str.startswith("Confirmed")]
        elif filter_view == "Suspicious Only":
            display_flagged = flagged_df[flagged_df["anomaly_user_status"] == "Suspicious — Keep Flagged"]
        else:
            display_flagged = flagged_df

        collected_confirmations: dict[str, dict] = {}
        changed_confirmations: dict[str, dict] = {}

        if display_flagged.empty:
            st.info(f"No transactions under '{filter_view}'.")
        else:
            fin_options = [c for c in VALID_FINANCIAL_CATEGORIES if c != "Unidentified"]
            dir_options = ["Debit", "Credit"]

            for _, row in display_flagged.iterrows():
                tid = str(row["transaction_id"])
                curr_dir = str(row["transaction_direction"]) if row["transaction_direction"] in dir_options else "Debit"
                curr_fcat = str(row["financial_category"]) if row["financial_category"] in fin_options else "Expense"
                curr_sub = str(row["spending_subcategory"])
                sub_opts = list(ALL_SUBCATEGORY_OPTIONS)
                if curr_sub not in sub_opts:
                    sub_opts.append(curr_sub)
                curr_status = str(row["anomaly_user_status"])
                if curr_status not in CONFIRMATION_STATUS_OPTIONS:
                    curr_status = "Confirmed — Genuine Transaction" if curr_status.startswith("Confirmed") else "Pending Review"

                accent_color = (
                    "#10B981" if curr_status.startswith("Confirmed")
                    else ("#EF4444" if curr_status == "Suspicious — Keep Flagged" else "#F59E0B")
                )
                dir_pill = "🔴 DEBIT (Money Out)" if curr_dir == "Debit" else "🟢 CREDIT (Money In)"

                with st.container(border=True):
                    # Header bar of transaction card
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.35rem;'>"
                        f"  <div>"
                        f"    <span style='font-weight:800;font-size:1.05rem;'>{tid}</span> &nbsp;·&nbsp; "
                        f"    <span>{row['date'].strftime('%d %b %Y')}</span> &nbsp;·&nbsp; "
                        f"    <span style='font-weight:700;'>{row['merchant']}</span> &nbsp;·&nbsp; "
                        f"    <span>{dir_pill}</span>"
                        f"  </div>"
                        f"  <div style='display:flex;align-items:center;gap:0.65rem;'>"
                        f"    <span style='font-size:1.25rem;font-weight:800;color:{accent_color};'>{fmt_inr(row['amount'])}</span>"
                        f"    <span style='padding:0.2rem 0.6rem;border-radius:999px;font-size:0.78rem;font-weight:700;background:{accent_color}22;color:{accent_color};border:1px solid {accent_color}66;'>{curr_status}</span>"
                        f"  </div>"
                        f"</div>"
                        f"<div style='font-size:0.86rem;opacity:0.88;margin-bottom:0.6rem;'>"
                        f"  <strong>Why Flagged:</strong> {row['anomaly_reason']} "
                        f"  (Z-score: <code>{row['amount_zscore']:.2f}</code> · Isolation Score: <code>{row['anomaly_score']:.4f}</code>)<br/>"
                        f"  <strong>Bank Statement Narration:</strong> <code>{str(row['description'])[:170]}</code>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    # 4 clear, directly clickable controls (no hidden table dropdowns!)
                    c_dir, c_fin, c_cat, c_dec = st.columns([0.9, 1.25, 1.35, 1.45])
                    sel_dir = c_dir.selectbox(
                        "Credit / Debit",
                        options=dir_options,
                        index=dir_options.index(curr_dir),
                        key=f"anom_dir_{tid}",
                    )
                    sel_fcat = c_fin.selectbox(
                        "Financial Type",
                        options=fin_options,
                        index=fin_options.index(curr_fcat),
                        key=f"anom_fin_{tid}",
                    )
                    sel_sub = c_cat.selectbox(
                        "Spending / Item Category",
                        options=sub_opts,
                        index=sub_opts.index(curr_sub),
                        key=f"anom_sub_{tid}",
                    )
                    sel_status = c_dec.selectbox(
                        "Confirmation Decision",
                        options=CONFIRMATION_STATUS_OPTIONS,
                        index=CONFIRMATION_STATUS_OPTIONS.index(curr_status),
                        key=f"anom_stat_{tid}",
                    )

                    entry = {
                        "transaction_direction": sel_dir,
                        "financial_category": sel_fcat,
                        "spending_subcategory": sel_sub,
                        "anomaly_user_status": sel_status,
                    }
                    collected_confirmations[tid] = entry

                    # Track only transactions whose values actually changed from active_df
                    if (
                        sel_dir != curr_dir
                        or sel_fcat != curr_fcat
                        or sel_sub != curr_sub
                        or sel_status != curr_status
                    ):
                        changed_confirmations[tid] = entry

        # Action bar stays outside the filter-empty branch so bulk confirmation ALWAYS works
        st.markdown("---")
        b1, b2 = st.columns([1.4, 1.1])
        rerun_clicked = b1.button(
            "🚀 Confirm Flagged Transactions & Re-Run Whole ML Model",
            type="primary",
            width="stretch",
            disabled=display_flagged.empty,
        )
        quick_confirm_clicked = b2.button(
            "⚡ Confirm All Pending & Re-Run Whole ML Model",
            width="stretch",
            disabled=pending_cnt == 0,
        )

        if rerun_clicked or quick_confirm_clicked:
            active_df_snapshot = st.session_state["active_df"]

            if quick_confirm_clicked:
                # Bulk confirmation operates on the COMPLETE active dataset (not just display_flagged)
                final_edits = build_confirm_all_pending_edits(
                    active_df_snapshot, visible_edits=collected_confirmations
                )
            else:
                # Individual confirmation updates ONLY transactions actually modified by the user
                final_edits = dict(changed_confirmations)

            if not final_edits:
                st.info("No pending changes detected to apply. Modify a transaction or click Confirm All Pending.")
            else:
                with st.spinner("Re-training ML classifiers, re-running Isolation Forest & recalculating all budgets..."):
                    df_retrained, rerun_stats = retrain_and_reevaluate_all_models(
                        active_df_snapshot, final_edits
                    )

                st.session_state["active_df"] = df_retrained
                st.session_state["reconciliation"] = reconcile_statement(
                    df_retrained, st.session_state["active_meta"]
                )
                persist_current_statement_state()
                # Clear cached widget keys for updated transactions so rerun reflects the new active_df cleanly
                for updated_tid in final_edits:
                    for prefix in ("anom_dir_", "anom_fin_", "anom_sub_", "anom_stat_"):
                        st.session_state.pop(f"{prefix}{updated_tid}", None)

                f1_info = ""
                if rerun_stats["cat_cv_f1"] is not None and rerun_stats["sub_cv_f1"] is not None:
                    f1_info = (
                        f" | Retrained Models — Category CV F1: {rerun_stats['cat_cv_f1']:.3f}, "
                        f"Subcategory CV F1: {rerun_stats['sub_cv_f1']:.3f}"
                    )
                st.session_state["last_reval_msg"] = (
                    f"🚀 Whole ML Model Re-Run Complete! Confirmed {rerun_stats['confirmed_total']} transaction(s) "
                    f"({rerun_stats['pending_remaining']} pending, {rerun_stats['suspicious_total']} suspicious). "
                    f"Verified Income: {fmt_inr(rerun_stats['before_income'])} → {fmt_inr(rerun_stats['after_income'])} | "
                    f"Verified Expenses: {fmt_inr(rerun_stats['before_expenses'])} → {fmt_inr(rerun_stats['after_expenses'])}"
                    f"{f1_info}."
                )
                st.rerun()
    else:
        st.success("No unusual transactions were flagged in this statement!")


# ===========================================================================
# TAB 6 — VERIFY ALL TRANSACTIONS & PRIVACY-SAFE EXPORT
# ===========================================================================
with tab6:
    st.subheader("✏️ Full Transaction Verification & Override")
    st.caption(
        "Edit any transaction's Financial Category or Spending Subcategory below and click "
        "**Save Edits** — every chart, budget, and future savings plan updates immediately."
    )

    edit_cols = [
        "transaction_id",
        "date",
        "transaction_direction",
        "merchant",
        "amount",
        "financial_category",
        "spending_subcategory",
        "prediction_source",
    ]
    edited_all = st.data_editor(
        df_all[edit_cols],
        column_config={
            "transaction_id": st.column_config.TextColumn("ID", disabled=True),
            "date": st.column_config.DatetimeColumn("Date", format="DD MMM YYYY", disabled=True),
            "transaction_direction": st.column_config.TextColumn("Direction", disabled=True),
            "merchant": st.column_config.TextColumn("Merchant / Counterparty", disabled=True),
            "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f", disabled=True),
            "financial_category": st.column_config.SelectboxColumn(
                "Financial Category", options=VALID_FINANCIAL_CATEGORIES
            ),
            "spending_subcategory": st.column_config.SelectboxColumn(
                "Spending Subcategory", options=ALL_SUBCATEGORY_OPTIONS
            ),
            "prediction_source": st.column_config.TextColumn("Source", disabled=True),
        },
        width="stretch",
        hide_index=True,
        num_rows="fixed",
        key="full_txn_editor",
    )

    btn_c1, btn_c2 = st.columns([1, 1])
    if btn_c1.button("💾 Save Category Edits to Dashboard", type="primary"):
        df_updated = st.session_state["active_df"].copy()
        df_updated["financial_category"] = edited_all["financial_category"].values
        df_updated["spending_subcategory"] = edited_all["spending_subcategory"].values
        df_updated["budget_bucket"] = df_updated["spending_subcategory"].map(SUBCATEGORY_BUCKET).fillna("Non-Expense")
        df_updated["review_required"] = False
        st.session_state["active_df"] = df_updated
        persist_current_statement_state()
        st.success("Category edits saved! All analytics & budgets updated.")
        st.rerun()

    safe_cols = [
        c
        for c in [
            "transaction_id",
            "date",
            "debit",
            "credit",
            "amount",
            "transaction_direction",
            "financial_category",
            "spending_subcategory",
            "budget_bucket",
            "anomaly_flag",
            "needs_anomaly_review",
            "anomaly_user_status",
        ]
        if c in df_all.columns
    ]
    csv_bytes = df_all[safe_cols].to_csv(index=False).encode("utf-8")
    btn_c2.download_button(
        "⬇️ Download Sanitised Verified CSV (Privacy-Safe)",
        data=csv_bytes,
        file_name="paisawise_verified_sanitised.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("🧪 Test a Single Transaction Narration")
    t1, t2, t3 = st.columns([2.4, 1.0, 1.0])
    sample_desc = t1.text_input(
        "Bank Narration / UPI Description",
        value="HDFC0MERUPI/Blinkit/blinkit.rzp@hdfcbank/UPI/Pay via Razorpay",
    )
    sample_dir = t2.selectbox("Direction", ["Debit", "Credit"], index=0)
    sample_amt = t3.number_input("Amount (₹)", min_value=1.0, max_value=500000.0, value=380.0, step=10.0)

    if st.button("Run Live Prediction"):
        test_row = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2026-12-15"),
                    "description": sample_desc,
                    "debit": sample_amt if sample_dir == "Debit" else 0.0,
                    "credit": sample_amt if sample_dir == "Credit" else 0.0,
                    "balance": 1000.0,
                }
            ]
        )
        test_feat = preprocess_and_engineer_features(test_row)
        ref_vals = df_all.loc[df_all["transaction_direction"] == sample_dir, "log_amount"]
        if len(ref_vals) > 1:
            test_feat["amount_zscore"] = (test_feat["log_amount"] - ref_vals.mean()) / (ref_vals.std(ddof=0) + 1e-9)
        test_pred = predict_with_models(test_feat, artifacts).iloc[0]

        render_kpi_cards(
            [
                {
                    "label": "Predicted Category",
                    "value": str(test_pred["financial_category"]),
                    "color": "#10B981",
                    "sub": f"Source: {test_pred['prediction_source']}",
                },
                {
                    "label": "Predicted Subcategory",
                    "value": str(test_pred["spending_subcategory"]),
                    "color": "#3B82F6",
                    "sub": f"Bucket: {test_pred['budget_bucket']}",
                },
                {
                    "label": "Anomaly Check",
                    "value": "⚠️ Unusual" if test_pred["needs_anomaly_review"] else "✅ Normal",
                    "color": "#EF4444" if test_pred["needs_anomaly_review"] else "#10B981",
                    "sub": str(test_pred["anomaly_reason"]),
                },
            ]
        )
