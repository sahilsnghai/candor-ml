"""
Browser smoke test of the real UI (ISSUES E-5): server in a subprocess, headless Chromium, a whole
guided run from upload to results, the forecast form, and the Models in use page. Fails on any JS error.
    uv run playwright install chromium     (once)
    uv run pytest -m ui
"""
import os
import socket
import subprocess
import sys
import time

import pytest

from conftest import ROOT, churn_like

pytestmark = [pytest.mark.slow, pytest.mark.ui]
sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def server(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "AUTOML_STORAGE": str(tmp_path / "storage"), "PYTHONWARNINGS": "ignore"}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            break
        except OSError:
            time.sleep(0.5)
    yield url
    proc.terminate()
    proc.wait(10)


@pytest.fixture
def page(server):
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:
            pytest.skip(f"no browser: {e} (run: uv run playwright install chromium)")
        pg = browser.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.goto(server)
        pg.evaluate("localStorage.clear()")
        yield pg
        browser.close()
        assert not errors, f"JavaScript errors: {errors}"


def test_guided_run_from_upload_to_results(page, tmp_path):
    csv = tmp_path / "churn.csv"
    df = churn_like(600)
    df["signup"] = "2024-01-01"
    df.to_csv(csv, index=False)
    page.set_input_files("#file", str(csv))
    page.wait_for_selector("#target")
    assert page.input_value("#target") == "churn"                        # guessed from the name
    page.wait_for_selector(".data-report")                               # data report (UX-2)
    page.get_by_text("What matters most?").wait_for()                     # goal question (UX-1)
    page.get_by_text("Catch as many real cases as possible").click()
    assert "AUC" in page.text_content("#side-panel")
    page.get_by_role("button", name="Next: How long can you wait? →").click()
    page.click("[data-preset=quick]")
    page.get_by_role("button", name="Next: Important checks →").click()
    page.get_by_text("Check fairness for these columns").wait_for()
    page.get_by_role("button", name="Next: Review and start →").click()
    page.get_by_text("Everything else uses safe defaults").wait_for()
    page.click("#start")
    page.wait_for_selector(".verdict", timeout=120000)                    # results page
    assert "right" in page.text_content(".verdict")
    page.wait_for_selector("#runs-list a")
    assert "CV AUC" in page.text_content("#runs-list")                    # runs ranked by CV score
    assert page.locator("#reproduce").count() == 1 and page.locator("#promote").count() == 1


def test_xlsx_upload_and_join_in_the_ui(page, tmp_path):
    import pandas as pd
    main = tmp_path / "training.xlsx"
    with pd.ExcelWriter(main, engine="openpyxl") as writer:
        churn_like(100).to_excel(writer, sheet_name="Main", index=False)
        churn_like(12).to_excel(writer, sheet_name="Other", index=False)
    join = tmp_path / "extra.xlsx"
    pd.DataFrame({"customer_id": range(100), "visits": range(100)}).to_excel(join, index=False)
    assert ".xlsx" in page.locator("#file").get_attribute("accept")
    page.set_input_files("#file", str(main))
    page.wait_for_selector("#target")
    assert page.input_value("#target") == "churn"
    page.get_by_text("Sheet: Main", exact=True).wait_for()
    page.get_by_text("100 rows", exact=True).wait_for()
    page.click("[data-mode=all]")
    page.get_by_text("Add columns from other files (optional)").wait_for()
    page.set_input_files("[data-join-upload]", str(join))
    page.wait_for_selector(".join-row [data-join-on][data-col=customer_id].checked")
    assert page.input_value("#target") == "churn"


def test_sample_data_in_one_click(page):
    """A first-time visitor with no file: click a sample, press Start, get a result."""
    page.click("[data-sample=churn]")
    page.get_by_text("Everything else uses safe defaults").wait_for()     # straight to "Review and start"
    assert "churn" in page.text_content("#side-panel")
    page.click("#start")
    page.wait_for_selector(".verdict", timeout=120000)
    assert "right" in page.text_content(".verdict")


def test_all_options_forecast_form_and_registry_page(page, tmp_path):
    import pandas as pd
    csv = tmp_path / "sales.csv"
    pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=120).astype(str),
        "sales": range(120),
        "city": "Hill Valley",
        "promotion": 1,
    }).to_csv(csv, index=False)
    page.set_input_files("#file", str(csv))
    page.wait_for_selector("#target")
    page.click("[data-mode=all]")
    page.click(".task-card[data-task=forecast]")
    page.get_by_text("2. Forecast settings").wait_for()
    assert "date" in page.text_content("#side-panel")                    # date column picked automatically
    assert page.get_by_text("TimesFM 3 (Google)").count() >= 1
    assert page.get_by_text("Models and score").count() == 0              # PyCaret sections hidden
    covariates = page.locator("[data-list='forecast.covariates']")
    assert "promotion" in covariates.all_text_contents()
    assert "city" not in covariates.all_text_contents()
    assert "date" not in covariates.all_text_contents()
    assert page.get_by_text("Only numeric columns can be used as values known in advance.").is_visible()
    page.goto(page.url.split("#")[0] + "#/registry")
    page.get_by_text("Nothing in use yet.").wait_for()


def test_help_page_renders_the_guide(page):
    page.click("a[href='#/help']")
    page.get_by_role("heading", name="Help: learn and use Candor").wait_for()
    assert page.locator(".help table").count() > 15                       # glossary, options, models, examples
    assert page.locator(".help pre").count() > 20                         # YAML examples
    assert page.locator("#help-11-19-examples-what-to-choose-and-why").count() == 1
    page.click(".help a[data-anchor='12-kaggle-datasets-to-practise-with']")    # in-page link, not the router
    assert page.url.endswith("#/help")
    assert page.locator(".help").inner_text().count("**") == 0              # no raw Markdown left


def test_join_editor_and_exclusive_pickers(page, tmp_path):
    import pandas as pd
    days = pd.date_range("2024-01-01", periods=120).astype(str)
    pd.DataFrame({"date": days, "shop": "A", "promo": 0, "sales": range(120)}).to_csv(tmp_path / "sales.csv", index=False)
    pd.DataFrame({"date": days[::10], "oil": 70.0, "region": "West"}).to_csv(tmp_path / "oil.csv", index=False)
    page.set_input_files("#file", str(tmp_path / "sales.csv"))
    page.wait_for_selector("#target")
    page.click("[data-mode=all]")
    page.click(".task-card[data-task=forecast]")
    page.get_by_text("Add columns from other files (optional)").wait_for()
    page.set_input_files("[data-join-upload]", str(tmp_path / "oil.csv"))     # upload without switching the table
    page.wait_for_selector(".join-row [data-join-on][data-col=date].checked")   # shared column pre-selected
    assert page.input_value("#target") == "sales"
    # ML-6: a joined column is past-only until its join is marked known in advance, which asks first
    cov = page.locator("[data-list='forecast.covariates'][data-col=oil]")
    assert cov.count() == 0 and "past-only" in page.text_content("#form-area")
    page.once("dialog", lambda d: d.dismiss())                                   # "No": stays past-only
    page.click("[data-join-kia='0']")
    assert not page.is_checked("[data-join-kia='0']") and cov.count() == 0
    page.once("dialog", lambda d: d.accept())                                    # "Yes, I know them ahead"
    page.click("[data-join-kia='0']")
    cov.wait_for()
    assert page.locator("[data-list='forecast.covariates'][data-col=region]").count() == 0
    cov.click()
    # promo picked as series disappears from covariates
    page.locator("[data-list='forecast.id_column'][data-col=promo]").click()
    assert page.locator("[data-list='forecast.covariates'][data-col=promo]").count() == 0
    page.click(".tab[data-tab=json]")
    js = page.text_content("#code")
    assert '"joins"' in js and '"oil"' in js and '"known_in_advance": true' in js


def test_leak_button_lets_the_training_rows_decide(page, tmp_path):
    """EXAM-2a: the whole-file leak check is only a preview; its button must not pick columns itself."""
    csv = tmp_path / "leaky.csv"
    churn_like(500, leak=True).to_csv(csv, index=False)
    page.set_input_files("#file", str(csv))
    page.get_by_text("preview on the whole file").wait_for(timeout=30000)
    page.click("#leak-ignore")
    page.get_by_text("checked on the training rows").first.wait_for()
    assert page.evaluate("S.form['data.leakage_check']") == "drop"
    assert "refund_amount" not in (page.evaluate("S.form['data.drop_columns']") or [])
