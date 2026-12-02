"""Streamlit Community Cloud entry point.

Community Cloud defaults to looking for ``streamlit_app.py``. Keeping this tiny
wrapper means the app deploys with the default main-file path, while all real
UI code stays in ``app.py`` (which also remains runnable directly).
"""

from app import main

main()
