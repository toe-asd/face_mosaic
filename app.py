"""
app.py — Automatic Face Mosaic Generator 的網頁使用者介面（Streamlit）入口。

執行方式：
    streamlit run app.py

左側導覽有兩個頁面：
  🙈 人臉馬賽克   ui/mosaic_page.py（不可逆的隱私遮蔽）
  🔐 加密與還原   ui/crypt_page.py （混沌加密 + LSB 隱寫，可用密碼還原；教學示範）
"""

import streamlit as st

st.set_page_config(page_title="Automatic Face Mosaic Generator", page_icon="🙈", layout="wide")

page = st.navigation([
    st.Page("ui/mosaic_page.py", title="人臉馬賽克", icon="🙈", default=True),
    st.Page("ui/crypt_page.py", title="加密與還原", icon="🔐"),
])
page.run()
