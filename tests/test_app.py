from pathlib import Path

from streamlit.testing.v1 import AppTest

import scoree_shared


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_loads_and_explains_analysis_flow():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()

    assert not app.exception
    assert any("Scoree · scoring de résiliation Telecom" in item.value for item in app.title)
    assert any("Lancer l’analyse complète" in item.label for item in app.button)

    app.switch_page("app_pages/profils.py").run()

    assert not app.exception
    assert any(
        "lancez l’analyse depuis" in item.value.lower()
        for item in app.info
    )


def test_deployed_dashboard_requests_bases_when_local_files_are_absent(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(scoree_shared, "PROJECT_ROOT", tmp_path)
    scoree_shared.load_source_bases.clear()

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()

    assert not app.exception
    assert any("Téléversez les deux fichiers" in item.value for item in app.info)
