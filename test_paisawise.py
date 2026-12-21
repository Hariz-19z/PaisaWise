"""End-to-end verification tests for PaisaWise core engine, fresh-start UI, and per-statement persistence."""

from pathlib import Path
import tempfile
import pandas as pd
from streamlit.testing.v1 import AppTest

from paisawise_core import (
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
    save_statement_user_state,
)


def _seed_uploaded_statement(at: AppTest, base: Path) -> pd.DataFrame:
    """Helper simulating an uploaded statement inside AppTest session state."""
    pdf_path = base / "data" / "Indian_Bank_Statement_Sep_Dec_2026.pdf"
    raw_bytes = pdf_path.read_bytes()
    artifacts = load_ml_artifacts(base / "paisawise_artifacts")
    df_raw, meta, _ = parse_bank_statement_pdf(raw_bytes)
    df_feat = preprocess_and_engineer_features(df_raw)
    df_pred = predict_with_models(df_feat, artifacts)
    df_pred["anomaly_user_status"] = df_pred["needs_anomaly_review"].map(
        {True: "Pending Review", False: "Not Flagged"}
    )
    fp = compute_statement_fingerprint(raw_bytes)
    meta["source"] = pdf_path.name
    meta["fingerprint"] = fp

    at.session_state["active_df"] = df_pred
    at.session_state["active_meta"] = meta
    at.session_state["reconciliation"] = reconcile_statement(df_pred, meta)
    at.session_state["active_source_key"] = f"test::{fp}"
    at.session_state["active_fingerprint"] = fp
    at.session_state["active_raw_pdf_bytes"] = raw_bytes
    return df_pred


def main():
    base = Path(__file__).resolve().parent
    pdf_path = base / "data" / "Indian_Bank_Statement_Sep_Dec_2026.pdf"
    raw_bytes = pdf_path.read_bytes()

    # 1. Test PDF -> ML inference -> Analytics
    df_raw, meta, skipped = parse_bank_statement_pdf(raw_bytes)
    recon = reconcile_statement(df_raw, meta)
    assert recon["all_passed"], f"Reconciliation failed: {recon}"
    assert len(df_raw) == 213 and len(skipped) == 0

    artifacts = load_ml_artifacts(base / "paisawise_artifacts")
    df_feat = preprocess_and_engineer_features(df_raw)
    df_pred = predict_with_models(df_feat, artifacts)
    df_pred["anomaly_user_status"] = df_pred["needs_anomaly_review"].map(
        {True: "Pending Review", False: "Not Flagged"}
    )
    analytics = compute_financial_analytics(df_pred)
    assert analytics["validation"]["credits_balanced"]
    assert analytics["validation"]["debits_balanced"]

    # 2. Test 2-input Overall Budget History Engine
    bud_over = compute_overall_budget_history(df_pred, monthly_budget=12000.0, desired_monthly_spend=10000.0)
    assert bud_over["is_over_budget"] is True
    assert len(bud_over["category_overview_df"]) == 7

    bud_under = compute_overall_budget_history(df_pred, monthly_budget=20000.0, desired_monthly_spend=18000.0)
    assert bud_under["is_over_budget"] is False

    # 3. Test Flexible Savings Planner across all 4 cadences
    for cadence, amt in [("Daily", 100.0), ("Weekly", 700.0), ("Monthly", 3000.0), ("Yearly", 36000.0)]:
        fplan = generate_flexible_savings_plan(
            df_pred, expected_monthly_income=16000.0, saving_amount=amt, cadence=cadence
        )
        assert fplan["cadence"] == cadence
        assert fplan["equiv_monthly_saving"] > 0

    gplan = generate_future_budget_plan(
        df_pred, expected_monthly_income=16000.0, savings_goal_amount=18000.0, goal_months=6
    )
    assert gplan["is_feasible"]
    print("CORE ENGINE TESTS (BUDGET HISTORY + FLEXIBLE CADENCES + ML): PASS")

    # 4. Test Per-Statement Fingerprint Persistence (Save & Restore on Same PDF Re-Upload)
    with tempfile.TemporaryDirectory() as tmpdir:
        fp = compute_statement_fingerprint(raw_bytes)
        df_edited = df_pred.copy()
        first_flagged_tid = df_edited.loc[df_edited["needs_anomaly_review"], "transaction_id"].iloc[0]
        df_edited.loc[df_edited["transaction_id"] == first_flagged_tid, "anomaly_user_status"] = "Confirmed — Genuine Transaction"
        df_edited.loc[df_edited["transaction_id"] == first_flagged_tid, "financial_category"] = "Expense"
        df_edited.loc[df_edited["transaction_id"] == first_flagged_tid, "spending_subcategory"] = "Shopping"

        save_statement_user_state(
            tmpdir,
            fp,
            df_edited,
            source_name="renamed_statement.pdf",
            budget_settings={"monthly_budget_total": 15500.0, "desired_monthly_spend": 13000.0},
        )

        # Simulate re-uploading the SAME PDF bytes in a fresh session
        df_restored, restored_meta = load_statement_user_state(tmpdir, fp, df_pred)
        assert restored_meta is not None
        assert restored_meta["budget_settings"]["monthly_budget_total"] == 15500.0
        assert restored_meta["budget_settings"]["desired_monthly_spend"] == 13000.0
        row_r = df_restored[df_restored["transaction_id"] == first_flagged_tid].iloc[0]
        assert row_r["anomaly_user_status"] == "Confirmed — Genuine Transaction"
        assert row_r["financial_category"] == "Expense"
        assert row_r["spending_subcategory"] == "Shopping"

        assert clear_statement_user_state(tmpdir, fp) is True
        _, meta_after_clear = load_statement_user_state(tmpdir, fp, df_pred)
        assert meta_after_clear is None
    print("PER-STATEMENT SAVE & RESTORE ON RE-UPLOAD TEST: PASS")

    # 5. Test Streamlit Fresh Start (NO pre-loaded statement & NO sidebar totals on open!)
    at_fresh = AppTest.from_file(str(base / "app.py"), default_timeout=30)
    at_fresh.run()
    assert not at_fresh.exception, f"Fresh start raised exception: {at_fresh.exception}"
    assert at_fresh.session_state["active_df"] is None, "Fresh start should NOT preload any statement!"
    sidebar_md_fresh = " ".join(m.value for m in at_fresh.sidebar.markdown)
    assert "Total Spent Money" not in sidebar_md_fresh
    assert "Connected ML Models" not in " ".join(s.value for s in at_fresh.sidebar.subheader)
    print("STREAMLIT FRESH-START (NO PRELOADED STATEMENT) TEST: PASS")

    # 6. Test Loaded Statement Dashboard, Empty Defaults, Zero vs Negative Warnings, Planner & Live Prediction
    at = AppTest.from_file(str(base / "app.py"), default_timeout=30)
    at.run()
    _seed_uploaded_statement(at, base)
    at.run()
    assert not at.exception

    sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
    assert "Total Spent Money" in sidebar_md
    assert "Total Credit Amount" in sidebar_md
    assert "Total Debit Amount" in sidebar_md
    print("STREAMLIT UPLOADED SIDEBAR SUMMARY TEST: PASS")

    # Verify Budget Tracker & Future Planner start EMPTY (None) with ZERO warnings/errors!
    assert at.number_input(key="budget_monthly_input").value is None
    assert at.number_input(key="budget_target_input").value is None
    assert at.number_input(key="flex_income").value is None
    assert at.number_input(key="flex_save_Monthly").value is None
    assert len(at.warning) == 0 and len(at.error) == 0
    print("STREAMLIT EMPTY DEFAULTS (NO PREFILLED 12K/10K/16K) TEST: PASS")

    # Verify entering 0 produces ZERO warnings and ZERO errors!
    at.number_input(key="budget_monthly_input").set_value(0.0)
    at.number_input(key="budget_target_input").set_value(0.0)
    at.number_input(key="flex_income").set_value(0.0)
    at.number_input(key="flex_save_Monthly").set_value(0.0).run()
    assert not at.exception
    assert len(at.warning) == 0 and len(at.error) == 0
    print("STREAMLIT ZERO-INPUT (NO WARNING/ERROR) TEST: PASS")

    # Verify entering negative amounts triggers clear warning!
    at.number_input(key="budget_monthly_input").set_value(-500.0)
    at.number_input(key="flex_income").set_value(-1000.0).run()
    assert not at.exception
    assert sum("Negative amount entered" in w.value for w in at.warning) == 2
    print("STREAMLIT NEGATIVE-INPUT WARNING TEST: PASS")

    # Verify entering positive amounts works and Apply button updates Budget Tracker
    at.number_input(key="budget_monthly_input").set_value(12000.0)
    at.number_input(key="budget_target_input").set_value(10000.0)
    at.number_input(key="flex_income").set_value(16000.0)
    at.number_input(key="flex_save_Monthly").set_value(3000.0).run()
    assert not at.exception

    apply_btn = [b for b in at.button if "Apply This Planned Monthly Spend" in b.label][0]
    apply_btn.click().run()
    assert not at.exception
    print("STREAMLIT FLEXIBLE PLANNER APPLY TEST: PASS")

    live_btn = [b for b in at.button if "Run Live Prediction" in b.label][0]
    live_btn.click().run()
    assert not at.exception
    print("STREAMLIT LIVE PREDICTION TEST: PASS")

    # Clean up test-created saved state file so user starts cleanly
    fp = compute_statement_fingerprint(raw_bytes)
    clear_statement_user_state(base / "data" / "saved_statements", fp)


if __name__ == "__main__":
    main()
