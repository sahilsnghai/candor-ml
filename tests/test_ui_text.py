"""ML-7: the UI tells users the limits of two checks (fast: texts and wiring, no browser)."""
from conftest import ROOT


def test_limit_notes_present():
    from app.options import all_options
    help_ = all_options()["result_help"]
    assert "approximate" in help_["reasons_approx"] and "SHAP" in help_["reasons_approx"]
    assert "exact" in help_["reasons_exact"].lower()
    assert "not flagged" in help_["leak_limits"] and "together" in help_["leak_limits"]
    js = (ROOT / "app/static/js/job.js").read_text() + (ROOT / "app/static/js/form.js").read_text()
    assert "reasons_approx" in js and "reasons_exact" in js and "reason_method" in js
    assert js.count("leak_limits") >= 2                                   # upload preview and results page
    assert "#/help/510-data-report-and-leak-warning" in js
    help_md = (ROOT / "docs/HELP.md").read_text()
    assert "### 5.10 Data report and leak warning" in help_md              # the link target exists
    assert "can leak even if it is not flagged" in help_md


def test_csv_predict_reports_the_reason_method():
    """predict.py prints which method made the reasons; the API passes it on (the UI picks the note from it)."""
    src = (ROOT / "src/predict.py").read_text()
    main = (ROOT / "app/main.py").read_text()
    assert "reason_method:" in src and '"reason_method"' in main
