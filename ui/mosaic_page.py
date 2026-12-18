"""
ui/mosaic_page.py — "Face Mosaic" page (loaded by app.py).

Detects faces, applies an irreversible mosaic, and lets the user add or
exclude regions by hand. All image processing lives in face_mosaic.py.
"""

import os

import streamlit as st

from face_mosaic import (
    KIND_FACE,
    KIND_MANUAL,
    MAX_BLOCK_SIZE,
    MIN_BLOCK_SIZE,
    MODE_MOSAIC,
    MODE_SECURE,
    MODE_SOLID,
    SUPPORTED_EXTENSIONS,
    FaceMosaicError,
    UnsupportedFormatError,
    detect_faces,
    draw_face_boxes,
    draw_grid,
    draw_regions,
    encode_image,
    load_image_from_bytes,
    process_image,
)

MODE_LABELS = {
    MODE_SECURE: "Secure mosaic (recommended)",
    MODE_MOSAIC: "Standard mosaic",
    MODE_SOLID: "Solid fill (safest)",
}
CANDIDATE_COLOR = (0, 200, 255)  # region not yet added (orange, BGR)

DEFAULTS = {
    "uploader_key": 0,     # bump to clear the uploader and manual regions
    "result": None,
    "result_params": None,
    "result_file_id": None,
    "detected_faces": [],
    "manual_regions": [],
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def clear_result() -> None:
    st.session_state.result = None
    st.session_state.result_params = None
    st.session_state.result_file_id = None
    st.session_state.detected_faces = []
    st.session_state.manual_regions = []


def reset_all() -> None:
    st.session_state.uploader_key += 1
    clear_result()


@st.cache_data(show_spinner=False)
def cached_decode(data: bytes, filename: str):
    return load_image_from_bytes(data, filename)


@st.cache_data(show_spinner=False)
def cached_detect_faces(data: bytes, filename: str, min_neighbors: int, profile: bool):
    image = load_image_from_bytes(data, filename)
    return detect_faces(image, min_neighbors=min_neighbors, detect_profile=profile)


def add_manual_region(region) -> None:
    st.session_state.manual_regions = st.session_state.manual_regions + [region]


def remove_manual_region(index: int) -> None:
    regions = list(st.session_state.manual_regions)
    regions.pop(index)
    st.session_state.manual_regions = regions


def grid_step(img_w: int, img_h: int) -> int:
    longest = max(img_w, img_h)
    for step in (50, 100, 200, 250, 500):
        if longest / step <= 12:
            return step
    return 1000


def error_text(exc: Exception) -> str:
    if isinstance(exc, UnsupportedFormatError):
        return "Unsupported file type. Please upload a JPG or PNG image."
    return "Could not read this image. The file may be damaged or not a valid image."


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio(
        "Masking mode", list(MODE_LABELS), format_func=MODE_LABELS.get,
        help="Secure: larger blocks on large faces, plus random noise and grid offset.\n\n"
             "Standard: fixed block size.\n\nSolid fill: paints the region black.",
    )
    block_size = st.slider("Block size", MIN_BLOCK_SIZE, MAX_BLOCK_SIZE, 15,
                           help="Larger blocks hide more detail.")
    detect_profile = st.checkbox("Detect profile faces", value=True)
    with st.expander("Advanced"):
        padding_pct = st.slider("Expand face box (%)", 0, 50, 10, step=5,
                                help="Also cover the forehead, chin and ears.")
        min_neighbors = st.slider("Detection strictness", 1, 15, 5,
                                  help="Lower finds more faces but may add false hits.")
    st.divider()
    st.button("🔄 Reset", on_click=reset_all, use_container_width=True)

# --------------------------------------------------------------------------- #
# Upload
# --------------------------------------------------------------------------- #
st.title("🙈 Face Mosaic")
st.caption("Automatically detect faces and pixelate them. Everything else stays unchanged. "
           "This mosaic cannot be undone.")

uploaded = st.file_uploader(
    "Upload an image (JPG / PNG)",
    type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
    key=f"uploader_{st.session_state.uploader_key}",
)
if uploaded is None:
    st.info("👆 Upload an image to get started.")
    st.stop()

data = uploaded.getvalue()
file_id = (uploaded.name, len(data), hash(data))
if st.session_state.result_file_id not in (None, file_id):
    clear_result()

try:
    original = cached_decode(data, uploaded.name)
except FaceMosaicError as exc:
    st.error(f"❌ {error_text(exc)}")
    st.stop()

img_h, img_w = original.shape[:2]
st.write(f"**File:** {uploaded.name} · **Size:** {img_w} × {img_h}")

# --------------------------------------------------------------------------- #
# Manual regions and exclusions
# --------------------------------------------------------------------------- #
with st.expander("✏️ Manual regions (ID numbers, plates, missed faces) and exclusions"):
    st.caption("Enter the top-left corner and size in pixels. The orange box shows the region; "
               "click **Add region** to keep it (red box M).")
    c_form, c_preview = st.columns([2, 3])
    with c_form:
        k = st.session_state.uploader_key
        r1, r2 = st.columns(2)
        new_x = r1.number_input("x", 0, img_w - 1, 0, step=5, key=f"mx_{k}")
        new_y = r2.number_input("y", 0, img_h - 1, 0, step=5, key=f"my_{k}")
        r3, r4 = st.columns(2)
        new_w = r3.number_input("Width", 1, img_w, min(100, img_w), step=5, key=f"mw_{k}")
        new_h = r4.number_input("Height", 1, img_h, min(100, img_h), step=5, key=f"mh_{k}")
        candidate = (int(new_x), int(new_y), int(new_w), int(new_h))
        st.button("➕ Add region", on_click=add_manual_region, args=(candidate,),
                  use_container_width=True)

        manual_regions = list(st.session_state.manual_regions)
        for i, (x, y, w, h) in enumerate(manual_regions):
            c_txt, c_del = st.columns([5, 1])
            c_txt.write(f"M{i + 1}: x={x}, y={y}, w={w}, h={h}")
            c_del.button("🗑️", key=f"del_{k}_{i}", on_click=remove_manual_region, args=(i,))

        detected = st.session_state.detected_faces
        excluded = []
        if detected:
            excluded = st.multiselect(
                "Exclude false detections",
                options=list(range(1, len(detected) + 1)),
                format_func=lambda i: f"F{i}",
                key=f"exclude_{k}_{min_neighbors}_{detect_profile}",
            )

    with c_preview:
        preview = draw_grid(original, grid_step(img_w, img_h))
        preview = draw_regions(preview, {KIND_MANUAL: manual_regions})
        preview = draw_face_boxes(preview, [candidate], CANDIDATE_COLOR, prefix="new")
        st.image(preview, channels="BGR", use_container_width=True)

# --------------------------------------------------------------------------- #
# Process
# --------------------------------------------------------------------------- #
params = (mode, block_size, padding_pct, min_neighbors, detect_profile,
          tuple(manual_regions), tuple(excluded))

if st.button("✨ Detect and apply mosaic", type="primary"):
    try:
        with st.spinner("Detecting faces…"):
            all_faces = cached_detect_faces(data, uploaded.name, min_neighbors, detect_profile)
            faces = [f for i, f in enumerate(all_faces, start=1) if i not in excluded]
            st.session_state.result = process_image(
                original, block_size, padding=padding_pct / 100, faces=faces,
                mode=mode, manual_regions=manual_regions,
            )
            st.session_state.detected_faces = all_faces
            st.session_state.result_params = params
            st.session_state.result_file_id = file_id
    except FaceMosaicError:
        st.error("❌ Processing failed. Please try another image.")
    else:
        st.rerun()

result = st.session_state.result

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Original")
    shown = original
    if result is not None:
        shown = draw_regions(original, {KIND_FACE: st.session_state.detected_faces,
                                        KIND_MANUAL: result.manual})
        st.caption("🟩 F = face · 🟥 M = manual region")
    st.image(shown, channels="BGR", use_container_width=True)
with col_right:
    st.subheader("Result")
    if result is None:
        st.info("Click **Detect and apply mosaic** to see the result.")
    else:
        st.image(result.image, channels="BGR", use_container_width=True)

if result is None:
    st.stop()

if not result.regions:
    st.warning("⚠️ No faces found. Try lowering detection strictness, or add a manual region.")
else:
    parts = [f"{result.face_count} face(s)"]
    if result.manual:
        parts.append(f"{len(result.manual)} manual region(s)")
    st.success(f"✅ Masked {' and '.join(parts)} ({MODE_LABELS[result.mode].split(' (')[0].lower()}).")

if st.session_state.result_params != params:
    st.info("ℹ️ Settings changed. Click **Detect and apply mosaic** again to update.")

# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
c1, c2 = st.columns([1, 3])
out_fmt = c1.radio("Format", ["PNG", "JPG"], horizontal=True)
stem = os.path.splitext(uploaded.name)[0]
ext = out_fmt.lower()
c2.download_button(
    f"⬇️ Download {out_fmt}",
    data=encode_image(result.image, out_fmt),
    file_name=f"{stem}_mosaic.{ext}",
    mime=f"image/{'png' if ext == 'png' else 'jpeg'}",
    type="primary",
)
