"""
ui/crypt_page.py — "Encrypted Mosaic" page (loaded by app.py).

Encrypt: detect faces → encrypt the original faces with AES-256-GCM
         → pixelate the faces → hide the encrypted data with LSB → download PNG.
Decrypt: encrypted PNG + password → verify and decrypt → paste the faces back.

All work is done by the face_crypt package; this file is only the interface.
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
    protect_image,
    psnr,
    restore_image,
)

ENC_KEY = "crypt_enc"
DEC_KEY = "crypt_dec"
st.session_state.setdefault(ENC_KEY, None)
st.session_state.setdefault(DEC_KEY, None)


def png_bytes(bgr) -> bytes:
    return fm.encode_image(bgr, "PNG")


class ReadError(Exception):
    """The uploaded file could not be decoded as an image."""


def read_upload(uploaded):
    try:
        return fm.load_image_from_bytes(uploaded.getvalue(), uploaded.name)
    except fm.FaceMosaicError:
        raise ReadError from None


READ_ERROR = "❌ Could not read this image. The file may be damaged or not a valid image."


st.title("🔐 Encrypted Mosaic")
st.caption("The result looks like a normal mosaic, but the original faces are encrypted and "
           "hidden inside it. Only someone with the password can restore them.")

tab_enc, tab_dec = st.tabs(["🔒 Encrypt", "🔓 Decrypt"])

# --------------------------------------------------------------------------- #
# Encrypt
# --------------------------------------------------------------------------- #
with tab_enc:
    enc_file = st.file_uploader("Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png"],
                                key="crypt_enc_upload")
    if enc_file is None:
        st.session_state[ENC_KEY] = None
        st.info("Upload an image with at least one face.")
    else:
        if (st.session_state[ENC_KEY] or {}).get("file_id") != enc_file.file_id:
            st.session_state[ENC_KEY] = None

        with st.form("crypt_enc_form"):
            c1, c2 = st.columns(2)
            pw1 = c1.text_input("Password", type="password")
            pw2 = c2.text_input("Confirm password", type="password")
            detect_profile = st.checkbox("Detect profile faces", value=True)
            with st.expander("Advanced"):
                lossless = st.checkbox(
                    "Lossless (store faces as PNG)", value=False,
                    help="Restores the faces exactly, but needs more space; small images may not fit.")
                auto_block = st.checkbox("Automatic block size", value=True)
                block_size = st.slider("Block size (when not automatic)",
                                       fm.MIN_BLOCK_SIZE, fm.MAX_BLOCK_SIZE, 20)
            submitted = st.form_submit_button("🔒 Encrypt", type="primary")

        if submitted:
            if not pw1:
                st.error("❌ Please enter a password.")
            elif pw1 != pw2:
                st.error("❌ The passwords don't match.")
            else:
                if len(pw1) < 8:
                    st.warning("⚠️ Passwords under 8 characters are easy to guess.")
                try:
                    with st.spinner("Detecting faces, encrypting and hiding the data…"):
                        original = read_upload(enc_file)
                        res = protect_image(original, pw1, lossless=lossless,
                                            block_size=None if auto_block else block_size,
                                            detect_profile=detect_profile)
                except ReadError:
                    st.error(READ_ERROR)
                except NoFaceError:
                    st.error("❌ No faces found. Try a photo with clearer frontal faces.")
                except CapacityError:
                    st.error("❌ The image is too small to hold the encrypted faces. "
                             "Try a larger image or turn off Lossless.")
                except FaceCryptError:
                    st.error("❌ Encryption failed. Please try another image.")
                else:
                    st.session_state[ENC_KEY] = {
                        "file_id": enc_file.file_id,
                        "name": os.path.splitext(enc_file.name)[0],
                        "original": original,
                        "result": res,
                        "png": png_bytes(res.image),
                    }

        enc = st.session_state[ENC_KEY]
        if enc is not None:
            res = enc["result"]
            left, right = st.columns(2)
            with left:
                st.subheader("Original")
                st.image(fm.draw_face_boxes(enc["original"], res.faces, prefix="F"),
                         channels="BGR", use_container_width=True)
            with right:
                st.subheader("Encrypted mosaic")
                st.image(res.image, channels="BGR", use_container_width=True)

            value = psnr(res.image, res.mosaic_only)
            m1, m2, m3 = st.columns(3)
            m1.metric("Faces", len(res.faces))
            m2.metric("Hidden data", f"{res.payload_size / 1024:,.1f} KB",
                      f"{res.payload_size / res.capacity:.1%} of capacity", delta_color="off")
            m3.metric("PSNR vs. plain mosaic", "∞" if math.isinf(value) else f"{value:.1f} dB",
                      help="Above 40 dB the hidden data is invisible to the eye.")

            st.success(f"✅ Encrypted {len(res.faces)} face(s). Keep the file as PNG and share "
                       "the password separately.")
            st.download_button("⬇️ Download encrypted PNG", data=enc["png"],
                               file_name=f"{enc['name']}_encrypted.png", mime="image/png",
                               type="primary")

# --------------------------------------------------------------------------- #
# Decrypt
# --------------------------------------------------------------------------- #
with tab_dec:
    dec_file = st.file_uploader("Upload an encrypted PNG", type=["png"], key="crypt_dec_upload",
                                help="PNG only: JPG compression destroys the hidden data.")
    if dec_file is None:
        st.session_state[DEC_KEY] = None
        st.info("Upload a PNG created on the Encrypt tab.")
    else:
        if (st.session_state[DEC_KEY] or {}).get("file_id") != dec_file.file_id:
            st.session_state[DEC_KEY] = None

        with st.form("crypt_dec_form"):
            pw = st.text_input("Password", type="password")
            submitted = st.form_submit_button("🔓 Decrypt", type="primary")

        if submitted:
            st.session_state[DEC_KEY] = None
            if not pw:
                st.error("❌ Please enter a password.")
            else:
                try:
                    with st.spinner("Reading the hidden data and checking the password…"):
                        encrypted = read_upload(dec_file)
                        res = restore_image(encrypted, pw)
                except ReadError:
                    st.error(READ_ERROR)
                except NoHiddenDataError:
                    st.error("❌ No hidden data found. The image may not come from this tool, "
                             "or it was converted, resized or re-compressed.")
                except AuthenticationError:
                    st.error("❌ Verification failed: wrong password, or the image was modified. "
                             "Nothing was restored.")
                except FaceCryptError:
                    st.error("❌ Could not decrypt. The hidden data is damaged or uses an "
                             "older, unsupported format.")
                else:
                    st.session_state[DEC_KEY] = {
                        "file_id": dec_file.file_id,
                        "name": os.path.splitext(dec_file.name)[0],
                        "encrypted": encrypted,
                        "result": res,
                        "png": png_bytes(res.image),
                    }

        dec = st.session_state[DEC_KEY]
        if dec is not None:
            res = dec["result"]
            left, right = st.columns(2)
            with left:
                st.subheader("Encrypted")
                st.image(dec["encrypted"], channels="BGR", use_container_width=True)
            with right:
                st.subheader("Restored")
                st.image(res.image, channels="BGR", use_container_width=True)
            st.success(f"✅ Password correct. Restored {len(res.faces)} face(s).")
            st.download_button("⬇️ Download restored PNG", data=dec["png"],
                               file_name=f"{dec['name']}_restored.png", mime="image/png",
                               type="primary")
