"""
Comprehensive tests for the Anomaly Investigation UI bug fix (all 7 required test cases)
plus fresh-start & per-statement persistence verification.
"""

from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from paisawise_core import (
    build_confirm_all_pending_edits,
    clear_statement_user_state,
    compute_statement_fingerprint,
    load_ml_artifacts,
    load_statement_user_state,
    parse_bank_statement_pdf,
    predict_with_models,
    preprocess_and_engineer_features,
    reconcile_statement,
    retrain_and_reevaluate_all_models,
)

BASE_DIR = Path(__file__).resolve().parent
APP_PATH = str(BASE_DIR / "app.py")
PDF_PATH = BASE_DIR / "data" / "Indian_Bank_Statement_Sep_Dec_2026.pdf"
SAVED_DIR = BASE_DIR / "data" / "saved_statements"


def _status_map(df: pd.DataFrame) -> dict[str, str]:
    flagged = df[df["needs_anomaly_review"]]
    return dict(zip(flagged["transaction_id"], flagged["anomaly_user_status"]))


def _get_button(at: AppTest, text_fragment: str):
    matches = [b for b in at.button if text_fragment in b.label]
    assert matches, f"Button containing {text_fragment!r} not found. Available: {[b.label for b in at.button]}"
    return matches[0]


def _get_filter_radio(at: AppTest):
    matches = [r for r in at.radio if r.key == "anom_card_filter"]
    assert matches, "Filter radio 'anom_card_filter' not found."
    return matches[0]


def _create_app_with_uploaded_statement() -> AppTest:
    raw_bytes = PDF_PATH.read_bytes()
    fp = compute_statement_fingerprint(raw_bytes)
    clear_statement_user_state(SAVED_DIR, fp)

    artifacts = load_ml_artifacts(BASE_DIR / "paisawise_artifacts")
    df_raw, meta, _ = parse_bank_statement_pdf(raw_bytes)
    df_feat = preprocess_and_engineer_features(df_raw)
    df_pred = predict_with_models(df_feat, artifacts)
    df_pred["anomaly_user_status"] = df_pred["needs_anomaly_review"].map(
        {True: "Pending Review", False: "Not Flagged"}
    )
    meta["source"] = PDF_PATH.name
    meta["fingerprint"] = fp

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    assert at.session_state["active_df"] is None  # Always starts fresh!

    at.session_state["active_df"] = df_pred
    at.session_state["active_meta"] = meta
    at.session_state["reconciliation"] = reconcile_statement(df_pred, meta)
    at.session_state["active_source_key"] = f"test::{fp}"
    at.session_state["active_fingerprint"] = fp
    at.session_state["active_raw_pdf_bytes"] = raw_bytes
    at.run()
    assert not at.exception
    return at


def test_1_and_5_individual_confirmation_and_category_edits():
    at = _create_app_with_uploaded_statement()

    df_before = at.session_state["active_df"].copy()
    flagged_before = df_before[df_before["needs_anomaly_review"]].sort_values("anomaly_score")
    assert len(flagged_before) >= 3
    target_tid = str(flagged_before.iloc[0]["transaction_id"])
    other_pending_tids = [
        str(tid)
        for tid in flagged_before["transaction_id"].tolist()[1:]
        if df_before.loc[df_before["transaction_id"] == tid, "anomaly_user_status"].iloc[0] == "Pending Review"
    ]
    assert len(other_pending_tids) >= 2

    at.selectbox(key=f"anom_fin_{target_tid}").set_value("Expense")
    at.selectbox(key=f"anom_sub_{target_tid}").set_value("Shopping")
    at.selectbox(key=f"anom_stat_{target_tid}").set_value("Confirmed — Genuine Transaction")

    _get_button(at, "Confirm Flagged Transactions & Re-Run Whole ML Model").click().run()
    assert not at.exception, f"Retraining raised exception: {at.exception}"
    assert any("Whole ML Model Re-Run Complete" in s.value for s in at.success)

    df_after = at.session_state["active_df"]
    row_target = df_after[df_after["transaction_id"] == target_tid].iloc[0]
    assert row_target["anomaly_user_status"] == "Confirmed — Genuine Transaction"
    assert row_target["financial_category"] == "Expense"
    assert row_target["spending_subcategory"] == "Shopping"

    for other_tid in other_pending_tids:
        other_status = df_after.loc[df_after["transaction_id"] == other_tid, "anomaly_user_status"].iloc[0]
        assert other_status == "Pending Review", f"{other_tid} was unexpectedly changed to {other_status}"

    # Verify it was ALSO persisted on disk so re-uploading the same PDF remembers it!
    fp = at.session_state["active_fingerprint"]
    df_restored, meta_r = load_statement_user_state(SAVED_DIR, fp, df_before)
    assert meta_r is not None
    assert df_restored.loc[df_restored["transaction_id"] == target_tid, "anomaly_user_status"].iloc[0] == "Confirmed — Genuine Transaction"
    assert df_restored.loc[df_restored["transaction_id"] == target_tid, "spending_subcategory"].iloc[0] == "Shopping"

    at.run()
    assert not at.exception
    df_rerun = at.session_state["active_df"]
    assert df_rerun.loc[df_rerun["transaction_id"] == target_tid, "anomaly_user_status"].iloc[0] == "Confirmed — Genuine Transaction"
    clear_statement_user_state(SAVED_DIR, fp)
    print("TEST 1, 5, 6, 7 (Individual confirm + category/subcategory edit + persistence + rerun): PASS")


def test_2_confirmed_only_filter_bulk_confirm_all_pending():
    at = _create_app_with_uploaded_statement()

    df0 = at.session_state["active_df"].copy()
    flagged_tids = df0[df0["needs_anomaly_review"]].sort_values("anomaly_score")["transaction_id"].tolist()
    assert len(flagged_tids) >= 5
    confirmed_tid = flagged_tids[0]
    suspicious_tid = flagged_tids[1]
    pending_tids = flagged_tids[2:]

    df_seed = df0.copy()
    df_seed.loc[df_seed["transaction_id"] == confirmed_tid, "anomaly_user_status"] = "Confirmed — Genuine Transaction"
    df_seed.loc[df_seed["transaction_id"] == suspicious_tid, "anomaly_user_status"] = "Suspicious — Keep Flagged"
    at.session_state["active_df"] = df_seed
    at.run()
    assert not at.exception

    _get_filter_radio(at).set_value("Confirmed Only").run()
    assert not at.exception
    displayed_stat_boxes = [s for s in at.selectbox if s.label == "Confirmation Decision"]
    assert len(displayed_stat_boxes) == 1

    _get_button(at, "Confirm All Pending & Re-Run Whole ML Model").click().run()
    assert not at.exception

    statuses = _status_map(at.session_state["active_df"])
    for ptid in pending_tids:
        assert statuses[ptid] == "Confirmed — Genuine Transaction"
    assert statuses[confirmed_tid] == "Confirmed — Genuine Transaction"
    assert statuses[suspicious_tid] == "Suspicious — Keep Flagged"

    at.run()
    assert not at.exception
    statuses_rerun = _status_map(at.session_state["active_df"])
    assert statuses_rerun[suspicious_tid] == "Suspicious — Keep Flagged"
    clear_statement_user_state(SAVED_DIR, at.session_state["active_fingerprint"])
    print("TEST 2 (Confirmed Only filter + Confirm All Pending across full dataset): PASS")


def test_3_suspicious_only_filter_does_not_modify_suspicious():
    at = _create_app_with_uploaded_statement()

    df0 = at.session_state["active_df"].copy()
    flagged_tids = df0[df0["needs_anomaly_review"]].sort_values("anomaly_score")["transaction_id"].tolist()
    suspicious_tids = flagged_tids[:2]
    pending_tids = flagged_tids[2:]

    df_seed = df0.copy()
    df_seed.loc[df_seed["transaction_id"].isin(suspicious_tids), "anomaly_user_status"] = "Suspicious — Keep Flagged"
    at.session_state["active_df"] = df_seed
    at.run()

    _get_filter_radio(at).set_value("Suspicious Only").run()
    assert not at.exception

    _get_button(at, "Confirm All Pending & Re-Run Whole ML Model").click().run()
    assert not at.exception

    statuses = _status_map(at.session_state["active_df"])
    for stid in suspicious_tids:
        assert statuses[stid] == "Suspicious — Keep Flagged"
    for ptid in pending_tids:
        assert statuses[ptid] == "Confirmed — Genuine Transaction"
    clear_statement_user_state(SAVED_DIR, at.session_state["active_fingerprint"])
    print("TEST 3 (Suspicious Only filter preserves Suspicious & confirms all Pending): PASS")


def test_4_all_flagged_bulk_confirm_updates_all_pending():
    at = _create_app_with_uploaded_statement()

    _get_filter_radio(at).set_value("All Flagged").run()
    assert not at.exception

    df_before = at.session_state["active_df"].copy()
    pending_before = df_before.loc[
        df_before["anomaly_user_status"] == "Pending Review", "transaction_id"
    ].tolist()
    assert len(pending_before) >= 5

    _get_button(at, "Confirm All Pending & Re-Run Whole ML Model").click().run()
    assert not at.exception

    df_after = at.session_state["active_df"]
    for ptid in pending_before:
        assert df_after.loc[df_after["transaction_id"] == ptid, "anomaly_user_status"].iloc[0] == "Confirmed — Genuine Transaction"
        assert at.selectbox(key=f"anom_stat_{ptid}").value == "Confirmed — Genuine Transaction"

    clear_statement_user_state(SAVED_DIR, at.session_state["active_fingerprint"])
    print("TEST 4 (All Flagged filter + Confirm All Pending + synced widget state): PASS")


def test_core_immutability_and_retraining_contract():
    df_orig = pd.read_csv(BASE_DIR / "data" / "paisawise_transactions_processed_private.csv")
    df_orig["date"] = pd.to_datetime(df_orig["date"])
    df_orig["anomaly_user_status"] = "Not Flagged"
    flagged_tids = df_orig.loc[df_orig["needs_anomaly_review"], "transaction_id"].tolist()
    df_orig.loc[df_orig["transaction_id"].isin(flagged_tids[:3]), "anomaly_user_status"] = "Pending Review"
    df_orig.loc[df_orig["transaction_id"] == flagged_tids[3], "anomaly_user_status"] = "Confirmed — Genuine Transaction"
    df_orig.loc[df_orig["transaction_id"] == flagged_tids[4], "anomaly_user_status"] = "Suspicious — Keep Flagged"

    snapshot_before = df_orig.copy(deep=True)
    edits = build_confirm_all_pending_edits(df_orig, visible_edits={})
    assert set(edits.keys()) == set(flagged_tids[:3])

    df_retrained, stats = retrain_and_reevaluate_all_models(df_orig, edits)
    pd.testing.assert_frame_equal(df_orig, snapshot_before)
    assert stats["cat_cv_f1"] is not None and stats["sub_cv_f1"] is not None
    print("CORE IMMUTABILITY & RETRAINING CONTRACT TEST: PASS")


if __name__ == "__main__":
    test_core_immutability_and_retraining_contract()
    test_1_and_5_individual_confirmation_and_category_edits()
    test_2_confirmed_only_filter_bulk_confirm_all_pending()
    test_3_suspicious_only_filter_does_not_modify_suspicious()
    test_4_all_flagged_bulk_confirm_updates_all_pending()
    print("\nALL ANOMALY CONFIRMATION & PERSISTENCE TESTS PASSED!")
