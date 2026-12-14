from streamlit.testing.v1 import AppTest
from src.config import ROOT


def test_streamlit_script_renders():
    app = AppTest.from_file(str(ROOT / 'app/streamlit_app.py')).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == 'Payment fraud risk demo'
