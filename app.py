import runpy
from pathlib import Path

# Оставляем `app.py` как минимальную точку входа в основной Streamlit-модуль.
TARGET = str(Path(__file__).with_name("app_with_stochastic_tab.py"))
runpy.run_path(TARGET, run_name="__main__")
