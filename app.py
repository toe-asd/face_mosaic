"""
app.py — web interface (Streamlit) for the Automatic Face Mosaic Generator.

Run:
    streamlit run app.py

Two pages in the sidebar:
  1. Face Mosaic       ui/mosaic_page.py  (irreversible mosaic)
  2. Encrypted Mosaic  ui/crypt_page.py   (AES-256-GCM + LSB, restorable with a password)
"""

import streamlit as st

st.set_page_config(page_title="Automatic Face Mosaic Generator", page_icon="🙈", layout="wide")

page = st.navigation([
    st.Page("ui/mosaic_page.py", title="Face Mosaic", icon="🙈", default=True),
    st.Page("ui/crypt_page.py", title="Encrypted Mosaic", icon="🔐"),
])
page.run()
