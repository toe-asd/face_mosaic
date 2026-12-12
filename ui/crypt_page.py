"""
ui/crypt_page.py — 「加密與還原」頁面（由 app.py 的導覽載入）。

加密：偵測人臉 → 原臉壓縮後以 AES-256-GCM 加密 → 臉部打馬賽克
      → 加密資料以 LSB 藏進馬賽克圖 → 下載 PNG。
還原：上傳加密後的 PNG ＋ 密碼 → AES-GCM 驗證並解密 → 把原臉貼回。

所有運算都呼叫 face_crypt 套件；本檔只負責使用者介面。
"""

import math
import os

import streamlit as st

import face_mosaic as fm
from face_crypt import (
    AuthenticationError,
    CapacityError,
    FaceCryptError,
    NoFaceError,
    NoHiddenDataError,
    cipher_analysis_image,
    comparison_image,
    face_psnr,
    protect_image,
    psnr,
    restore_image,
)

ENC_KEY = "crypt_enc"   # 加密結果（dict）
DEC_KEY = "crypt_dec"   # 還原結果（dict）
st.session_state.setdefault(ENC_KEY, None)
st.session_state.setdefault(DEC_KEY, None)


def png_bytes(bgr) -> bytes:
    return fm.encode_image(bgr, "PNG")


def fmt_db(value: float) -> str:
    return "∞（完全相同）" if math.isinf(value) else f"{value:.1f} dB"


def read_upload(uploaded):
    """讀取上傳檔，錯誤統一以 FaceCryptError 拋出。"""
    try:
        return fm.load_image_from_bytes(uploaded.getvalue(), uploaded.name)
    except fm.FaceMosaicError as exc:
        raise FaceCryptError(str(exc)) from None


# --------------------------------------------------------------------------- #
# 頁首
# --------------------------------------------------------------------------- #
st.title("🔐 人臉馬賽克加密與還原")
st.caption("加密後的圖片看起來和一般馬賽克一樣；原本的臉以密碼加密後藏在圖片裡，"
           "只有知道密碼的人能還原。")

tab_enc, tab_dec = st.tabs(["🔒 加密", "🔓 還原"])

# --------------------------------------------------------------------------- #
# 加密
# --------------------------------------------------------------------------- #
with tab_enc:
    enc_file = st.file_uploader("上傳要保護的圖片（JPG / JPEG / PNG）",
                                type=["jpg", "jpeg", "png"], key="crypt_enc_upload")
    if enc_file is None:
        st.session_state[ENC_KEY] = None
        st.info("請先上傳一張含有人臉的圖片。")
    else:
        if (st.session_state[ENC_KEY] or {}).get("file_id") != enc_file.file_id:
            st.session_state[ENC_KEY] = None   # 換了圖片就清掉舊結果

        with st.form("crypt_enc_form"):
            c1, c2 = st.columns(2)
            pw1 = c1.text_input("設定密碼", type="password")
            pw2 = c2.text_input("再輸入一次密碼", type="password")
            o1, o2, o3 = st.columns(3)
            lossless = o1.checkbox(
                "無損保存原臉（PNG）", value=False,
                help="預設以 JPEG 品質 90 壓縮原臉，還原後與原圖有些微差異（PSNR 約 34 dB 以上）。"
                     "勾選後可完全還原，但資料量較大，小圖可能容量不足。",
            )
            detect_profile = o2.checkbox("同時偵測側臉", value=True)
            auto_block = o3.checkbox("自動決定馬賽克大小", value=True,
                                     help="自動：每張臉使用 max(16, 臉寬 ÷ 10) 像素的方塊。")
            block_size = st.slider("馬賽克 Block Size（取消「自動」時使用）",
                                   fm.MIN_BLOCK_SIZE, fm.MAX_BLOCK_SIZE, 20)
            submitted = st.form_submit_button("🔒 加密", type="primary")

        if submitted:
            if not pw1:
                st.error("❌ 請輸入密碼。")
            elif pw1 != pw2:
                st.error("❌ 兩次輸入的密碼不一致。")
            else:
                if len(pw1) < 8:
                    st.warning("⚠️ 密碼少於 8 個字元，容易被猜中，建議使用更長的密碼。")
                try:
                    with st.spinner("正在偵測人臉、加密並藏入資料…（金鑰推導約需 1 秒）"):
                        original = read_upload(enc_file)
                        res = protect_image(original, pw1, lossless=lossless,
                                            block_size=None if auto_block else block_size,
                                            detect_profile=detect_profile)
                        # 報告圖需要密碼，所以在這裡先算好，之後不保留密碼
                        cipher_img = cipher_analysis_image(res.plaintext, res.ciphertext, pw1, res.salt, res.nonce)
                except NoFaceError as exc:
                    st.error(f"❌ {exc}")
                except CapacityError as exc:
                    st.error(f"❌ {exc}")
                except FaceCryptError as exc:
                    st.error(f"❌ 加密失敗：{exc}")
                else:
                    st.session_state[ENC_KEY] = {
                        "file_id": enc_file.file_id,
                        "name": os.path.splitext(enc_file.name)[0],
                        "original": original,
                        "result": res,
                        "png": png_bytes(res.image),
                        "comparison": comparison_image(original, res.mosaic_only, res.image),
                        "cipher": cipher_img,
                    }

        enc = st.session_state[ENC_KEY]
        if enc is not None:
            res = enc["result"]
            left, right = st.columns(2)
            with left:
                st.subheader("原始圖片")
                st.image(fm.draw_face_boxes(enc["original"], res.faces, prefix="F"),
                         channels="BGR", use_container_width=True)
            with right:
                st.subheader("加密後（馬賽克 ＋ 藏入資料）")
                st.image(res.image, channels="BGR", use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("人臉", f"{len(res.faces)} 張")
            m2.metric("每通道 LSB", f"{res.lsb_bits} bit")
            m3.metric("藏入資料", f"{res.payload_size / 1024:,.1f} KB",
                      f"佔容量 {res.payload_size / res.capacity:.1%}", delta_color="off")
            m4.metric("與純馬賽克圖的 PSNR", fmt_db(psnr(res.image, res.mosaic_only)),
                      help="越高代表藏入資料造成的變化越不明顯；超過 40 dB 時肉眼幾乎看不出差異。")

            st.success(f"✅ 已加密 {len(res.faces)} 張臉。請下載 PNG 檔，並把密碼另外交給需要還原的人。")
            st.download_button("⬇️ 下載加密後的 PNG", data=enc["png"],
                               file_name=f"{enc['name']}_encrypted.png", mime="image/png", type="primary")

            with st.expander("📊 報告用圖：比較圖與加密特性"):
                st.markdown("**比較圖**：原圖｜加密後｜加密圖與純馬賽克圖的差異 × 50"
                            "（藏入的資料分布在整張圖的最低位元）")
                st.image(enc["comparison"], channels="BGR", use_container_width=True)
                st.download_button("⬇️ 下載 comparison.png", data=png_bytes(enc["comparison"]),
                                   file_name="comparison.png", mime="image/png")
                st.markdown("**AES-256-GCM 加密特性**：上排為明文／密文的位元組分布（密文應接近均勻），"
                            "下排為密碼只差一個字元時的兩份密文（金鑰敏感度：密文完全不同）")
                st.image(enc["cipher"], channels="BGR", use_container_width=True)
                st.download_button("⬇️ 下載 cipher_analysis.png", data=png_bytes(enc["cipher"]),
                                   file_name="cipher_analysis.png", mime="image/png")

# --------------------------------------------------------------------------- #
# 還原
# --------------------------------------------------------------------------- #
with tab_dec:
    dec_file = st.file_uploader("上傳加密後的 PNG", type=["png"], key="crypt_dec_upload",
                                help="只接受 PNG：JPG 等有損格式會破壞藏在最低位元的資料。")
    if dec_file is None:
        st.session_state[DEC_KEY] = None
        st.info("請上傳由「🔒 加密」產生的 PNG 檔。")
    else:
        if (st.session_state[DEC_KEY] or {}).get("file_id") != dec_file.file_id:
            st.session_state[DEC_KEY] = None

        with st.form("crypt_dec_form"):
            pw = st.text_input("密碼", type="password")
            ref_file = st.file_uploader("（選用）上傳原始圖片，計算還原品質 PSNR",
                                        type=["jpg", "jpeg", "png"], key="crypt_ref_upload")
            submitted = st.form_submit_button("🔓 還原", type="primary")

        if submitted:
            if not pw:
                st.error("❌ 請輸入密碼。")
            else:
                try:
                    with st.spinner("正在讀取藏入的資料並驗證密碼…"):
                        encrypted = read_upload(dec_file)
                        res = restore_image(encrypted, pw)
                        psnrs = None
                        if ref_file is not None:
                            reference = read_upload(ref_file)
                            if reference.shape == res.image.shape:
                                psnrs = face_psnr(reference, res.image, res.faces)
                            else:
                                st.warning("⚠️ 原始圖片的尺寸與加密圖不同，無法計算 PSNR。")
                except NoHiddenDataError:
                    st.session_state[DEC_KEY] = None
                    st.error("❌ 這張圖片裡找不到藏入的資料。可能不是本工具加密的圖，"
                             "或已被轉檔、縮放、截圖、重新壓縮過。")
                except AuthenticationError:
                    st.session_state[DEC_KEY] = None
                    st.error("❌ 驗證失敗：密碼錯誤，或圖片在加密後被修改過。未產生任何結果。")
                except FaceCryptError as exc:
                    st.session_state[DEC_KEY] = None
                    st.error(f"❌ 還原失敗：{exc}")
                else:
                    st.session_state[DEC_KEY] = {
                        "file_id": dec_file.file_id,
                        "name": os.path.splitext(dec_file.name)[0],
                        "encrypted": encrypted,
                        "result": res,
                        "png": png_bytes(res.image),
                        "psnr": psnrs,
                    }

        dec = st.session_state[DEC_KEY]
        if dec is not None:
            res = dec["result"]
            left, right = st.columns(2)
            with left:
                st.subheader("加密後的圖片")
                st.image(dec["encrypted"], channels="BGR", use_container_width=True)
            with right:
                st.subheader("還原結果")
                st.image(res.image, channels="BGR", use_container_width=True)

            st.success(f"✅ 密碼正確，已還原 {len(res.faces)} 張臉。")
            if dec["psnr"]:
                cols = st.columns(min(len(dec["psnr"]), 4))
                for i, value in enumerate(dec["psnr"]):
                    cols[i % len(cols)].metric(f"人臉 #{i + 1} PSNR", fmt_db(value))
                st.caption("PSNR 越高越接近原圖：∞ 表示完全相同（無損模式），"
                           "30 dB 以上肉眼就很難看出差異。")
            st.download_button("⬇️ 下載還原後的 PNG", data=dec["png"],
                               file_name=f"{dec['name']}_restored.png", mime="image/png", type="primary")
