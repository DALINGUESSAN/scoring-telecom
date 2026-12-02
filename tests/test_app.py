from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_renders_and_profile_page_loads():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()

    assert not app.exception
    assert any("Du profil client au ciblage" in item.value for item in app.title)

    app.switch_page("app_pages/profils.py").run()

    assert not app.exception
    assert any("Analyse du profil des clients" in item.value for item in app.title)
    assert len(app.get("plotly_chart")) >= 3

    app.segmented_control(key="profile_type").set_value("Quantitative").run()

    assert not app.exception
    assert len(app.get("plotly_chart")) >= 4

    app.switch_page("app_pages/comparaison.py").run()

    assert not app.exception
    assert any("Comparer les règles de ciblage" in item.value for item in app.title)

    app.switch_page("app_pages/ciblages.py").run()

    assert not app.exception
    assert any("Construire et exporter une cible" in item.value for item in app.title)


def test_dashboard_explains_uploads_when_local_bases_are_missing(
    monkeypatch, tmp_path
):
    import app_shared

    monkeypatch.setattr(app_shared, "PROJECT_ROOT", tmp_path)
    app_shared._load_bases.clear()

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()

    assert not app.exception
    assert any("Téléversez les bases 2025 et 2026" in item.value for item in app.info)
