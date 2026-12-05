"""
app.py — Automatic Face Mosaic Generator 的網頁使用者介面（Streamlit）。

執行方式：
    streamlit run app.py
"""

import os

import streamlit as st

from face_mosaic import (
    KIND_CODE,
    KIND_FACE,
    KIND_LABELS,
    KIND_MANUAL,
    MAX_BLOCK_SIZE,
    MIN_BLOCK_SIZE,
    MODE_MOSAIC,
    MODE_SECURE,
    MODE_SOLID,
    SUPPORTED_EXTENSIONS,
    FaceMosaicError,
    detect_codes,
    detect_faces,
    draw_face_boxes,
    draw_grid,
    draw_regions,
    encode_image,
    load_image_from_bytes,
    process_image,
)

st.set_page_config(page_title="Automatic Face Mosaic Generator", page_icon="🙈", layout="wide")

MODE_LABELS = {
    MODE_SECURE: "加強馬賽克（建議）",
    MODE_MOSAIC: "標準馬賽克",
    MODE_SOLID: "純色遮蔽（最安全）",
}
CANDIDATE_COLOR = (0, 200, 255)  # 尚未加入的候選框（橘黃色, BGR）

# --------------------------------------------------------------------------- #
# Session State 初始化
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "uploader_key": 0,     # 改變此值即可清空 file_uploader 與手動區域表格（用於重設）
    "result": None,        # 最近一次的 ProcessResult
    "result_params": None,
    "result_file_id": None,
    "detected_faces": [],  # 最近一次偵測到的所有人臉（含被排除的），用於編號與排除
    "manual_regions": [],  # 使用者手動加入的遮蔽區域 [(x, y, w, h), ...]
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
    """重設：清除結果、已上傳的圖片與手動區域。"""
    st.session_state.uploader_key += 1
    clear_result()


@st.cache_data(show_spinner=False)
def cached_decode(data: bytes, filename: str):
    return load_image_from_bytes(data, filename)


@st.cache_data(show_spinner=False)
def cached_detect_faces(data: bytes, filename: str, min_neighbors: int, profile: bool):
    """人臉偵測結果依「圖片內容 + 偵測參數」快取；只調整遮蔽參數時不必重新偵測。"""
    image = load_image_from_bytes(data, filename)
    return detect_faces(image, min_neighbors=min_neighbors, detect_profile=profile)


@st.cache_data(show_spinner=False)
def cached_detect_codes(data: bytes, filename: str):
    return detect_codes(load_image_from_bytes(data, filename))


def add_manual_region(region) -> None:
    st.session_state.manual_regions = st.session_state.manual_regions + [region]


def remove_manual_region(index: int) -> None:
    regions = list(st.session_state.manual_regions)
    regions.pop(index)
    st.session_state.manual_regions = regions


def clear_manual_regions() -> None:
    st.session_state.manual_regions = []


def grid_step(img_w: int, img_h: int) -> int:
    """依圖片大小挑選合適的格線間距。"""
    longest = max(img_w, img_h)
    for step in (50, 100, 200, 250, 500):
        if longest / step <= 12:
            return step
    return 1000


# --------------------------------------------------------------------------- #
# 側邊欄：參數設定
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ 參數設定")
    mode = st.radio(
        "隱私保護模式", list(MODE_LABELS), format_func=MODE_LABELS.get,
        help=(
            "標準：固定 Block Size 的平均色馬賽克。\n\n"
            "加強：依區域大小自動放大 Block、加入隨機雜訊、網格隨機位移，"
            "降低被 AI 辨識或「去馬賽克」的風險。\n\n"
            "純色：完全遮蓋，不保留任何資訊。"
        ),
    )
    block_size = st.slider(
        "Mosaic Block Size（馬賽克方塊大小）",
        min_value=MIN_BLOCK_SIZE, max_value=MAX_BLOCK_SIZE, value=15, step=1,
        help="數值越大，方塊越大、細節越不明顯；數值越小，保留越多細節。",
    )
    max_blocks, noise = 6, 12
    if mode == MODE_SECURE:
        max_blocks = st.slider(
            "每個區域最多切成幾格（長邊）", 3, 16, 6,
            help="越少越安全。大的區域會自動使用更大的 Block，確保五官輪廓無法辨識。",
        )
        noise = st.slider(
            "隨機雜訊強度", 0, 40, 12,
            help="在每個 Block 的平均色加上隨機擾動，干擾以色塊比對身分。",
        )

    st.subheader("偵測項目")
    detect_codes_on = st.checkbox(
        "自動偵測並遮蔽 QR Code／條碼", value=True,
        help="QR Code 與條碼常含網址、帳號、票券或訂單資訊。"
             "無論選擇哪種模式，條碼都會使用足夠大的 Block，確保無法被掃描。",
    )
    padding_pct = st.slider(
        "人臉範圍擴大（%）", 0, 50, 10, step=5,
        help="Haar 偵測框通常只包含五官，適度擴大可一併遮住額頭、下巴與耳朵。",
    )
    min_neighbors = st.slider(
        "人臉偵測嚴格度（minNeighbors）", 1, 15, 5,
        help="越小越容易偵測到人臉（但可能誤判）；越大越嚴格（可能漏掉人臉）。",
    )
    detect_profile = st.checkbox("同時偵測側臉", value=True)
    show_boxes = st.checkbox("在原圖上標示偵測框", value=True)
    st.divider()
    st.button("🔄 重設", on_click=reset_all, use_container_width=True,
              help="清除目前結果、手動區域，並重新選擇圖片")

# --------------------------------------------------------------------------- #
# 主畫面：上傳
# --------------------------------------------------------------------------- #
st.title("🙈 Automatic Face Mosaic Generator")
st.caption("自動偵測圖片中的人臉與 QR Code／條碼並套用馬賽克，也可手動框選其他敏感區域；"
           "其餘區域保持原樣。")

uploaded = st.file_uploader(
    "上傳圖片（JPG / JPEG / PNG）",
    type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
    key=f"uploader_{st.session_state.uploader_key}",
)

if uploaded is None:
    st.info("👆 請先上傳一張圖片。")
    st.stop()

data = uploaded.getvalue()
file_id = (uploaded.name, len(data), hash(data))

# 換了新圖片 -> 清除舊結果
if st.session_state.result_file_id not in (None, file_id):
    clear_result()

# ---- 讀取圖片（處理格式不支援 / 檔案損毀） ----
try:
    original = cached_decode(data, uploaded.name)
except FaceMosaicError as exc:
    st.error(f"❌ {exc}")
    st.stop()

img_h, img_w = original.shape[:2]
st.write(f"**檔名：** {uploaded.name}　**尺寸：** {img_w} × {img_h}（寬 × 高）")

# --------------------------------------------------------------------------- #
# 手動遮蔽區域 + 排除誤判
# --------------------------------------------------------------------------- #
with st.expander("✏️ 手動遮蔽區域／排除誤判（車牌、文件、名牌、漏偵測的臉…）", expanded=False):
    st.markdown(
        "輸入要遮蔽區域的**左上角座標 (x, y)** 與 **寬度、高度**（像素），"
        "右側預覽會即時以 **橘框** 顯示位置；確認後按「➕ 加入此區域」，就會變成 **紅框 (M)**。"
        "可重複加入多個區域。"
    )
    c_form, c_preview = st.columns([2, 3])
    with c_form:
        k = st.session_state.uploader_key
        r1c1, r1c2 = st.columns(2)
        new_x = r1c1.number_input("x（左）", 0, img_w - 1, 0, step=5, key=f"mx_{k}")
        new_y = r1c2.number_input("y（上）", 0, img_h - 1, 0, step=5, key=f"my_{k}")
        r2c1, r2c2 = st.columns(2)
        new_w = r2c1.number_input("寬度", 1, img_w, min(100, img_w), step=5, key=f"mw_{k}")
        new_h = r2c2.number_input("高度", 1, img_h, min(100, img_h), step=5, key=f"mh_{k}")
        candidate = (int(new_x), int(new_y), int(new_w), int(new_h))
        st.button("➕ 加入此區域", on_click=add_manual_region, args=(candidate,),
                  use_container_width=True)

        manual_regions = list(st.session_state.manual_regions)
        if manual_regions:
            st.markdown("**已加入的區域：**")
            for i, (x, y, w, h) in enumerate(manual_regions):
                c_txt, c_del = st.columns([5, 1])
                c_txt.write(f"M{i + 1}：x={x}, y={y}, 寬={w}, 高={h}")
                c_del.button("🗑️", key=f"del_{k}_{i}", on_click=remove_manual_region, args=(i,),
                             help=f"刪除 M{i + 1}")
            st.button("清除全部手動區域", on_click=clear_manual_regions)
        show_grid = st.checkbox("顯示座標格線", value=True)

        st.divider()
        detected = st.session_state.detected_faces
        excluded = []
        if detected:
            excluded = st.multiselect(
                "排除誤判的人臉（不遮蔽）",
                options=list(range(1, len(detected) + 1)),
                format_func=lambda i: f"F{i}",
                key=f"exclude_{k}_{min_neighbors}_{detect_profile}",
                help="對照原圖上的綠框編號；被排除的框不會套用馬賽克。",
            )
        else:
            st.caption("執行一次偵測後，可在這裡排除被誤判成人臉的區域。")

    with c_preview:
        preview_manual = draw_grid(original, grid_step(img_w, img_h)) if show_grid else original
        preview_manual = draw_regions(preview_manual, {KIND_MANUAL: manual_regions})
        preview_manual = draw_face_boxes(preview_manual, [candidate], CANDIDATE_COLOR, prefix="new")
        st.image(preview_manual, channels="BGR", use_container_width=True)

# --------------------------------------------------------------------------- #
# 處理
# --------------------------------------------------------------------------- #
params = (mode, block_size, max_blocks, noise, padding_pct, min_neighbors, detect_profile,
          detect_codes_on, tuple(manual_regions), tuple(excluded))

if st.button("✨ 偵測並套用馬賽克", type="primary"):
    try:
        with st.spinner("正在偵測並處理中…"):
            all_faces = cached_detect_faces(data, uploaded.name, min_neighbors, detect_profile)
            faces = [f for i, f in enumerate(all_faces, start=1) if i not in excluded]
            codes = cached_detect_codes(data, uploaded.name) if detect_codes_on else []
            st.session_state.result = process_image(
                original, block_size, padding=padding_pct / 100, faces=faces, codes=codes,
                mode=mode, max_blocks=max_blocks, noise=noise, manual_regions=manual_regions,
            )
            st.session_state.detected_faces = all_faces
            st.session_state.result_params = params
            st.session_state.result_file_id = file_id
    except FaceMosaicError as exc:
        st.error(f"❌ 處理失敗：{exc}")
    else:
        # 上方的「排除誤判」區塊在本次執行時已先畫好；重新執行一次讓它顯示最新的偵測編號
        st.rerun()

result = st.session_state.result

# ---- 並排顯示：原圖 / 結果 ----
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("原始圖片")
    preview = original
    if result is not None and show_boxes:
        preview = draw_regions(original, {
            KIND_FACE: st.session_state.detected_faces,
            KIND_CODE: result.codes,
            KIND_MANUAL: result.manual,
        })
        st.caption("🟩 F = 人臉　🟦 Q = QR Code／條碼　🟥 M = 手動區域")
    st.image(preview, channels="BGR", use_container_width=True)

with col_right:
    st.subheader("處理結果")
    if result is None:
        st.info("按下「偵測並套用馬賽克」以產生結果。")
    else:
        st.image(result.image, channels="BGR", use_container_width=True)

if result is None:
    st.stop()

# ---- 結果摘要與提示 ----
n_faces, n_codes, n_manual = result.face_count, len(result.codes), len(result.manual)
n_excluded = len(st.session_state.detected_faces) - n_faces

if not st.session_state.detected_faces:
    st.warning(
        "⚠️ 沒有偵測到任何人臉。可以嘗試：調低「人臉偵測嚴格度」、開啟「同時偵測側臉」，"
        "或在「手動遮蔽區域」中自行框選。"
    )

if not result.regions:
    st.warning("⚠️ 沒有任何需要遮蔽的區域，圖片未做任何修改。")
else:
    parts = [f"人臉 {n_faces} 處"]
    if detect_codes_on:
        parts.append(f"QR Code／條碼 {n_codes} 處")
    if n_manual:
        parts.append(f"手動區域 {n_manual} 處")
    extra = f"（已排除 {n_excluded} 個誤判）" if n_excluded else ""
    st.success(f"✅ 已以「{MODE_LABELS[result.mode]}」遮蔽：{'、'.join(parts)}{extra}。")
    with st.expander("查看所有遮蔽區域"):
        st.table([{"種類": KIND_LABELS[r.kind], "x": r.bbox[0], "y": r.bbox[1],
                   "width": r.bbox[2], "height": r.bbox[3],
                   "實際 Block Size": (r.block_size if r.block_size else "純色")}
                  for r in result.regions])

st.caption("🔍 請對照左圖的框線，確認所有人臉與敏感資訊都有被涵蓋；"
           "自動偵測無法辨識文字、車牌、證件等內容，這些請用「手動遮蔽區域」補上。")

if st.session_state.result_params != params:
    st.info("ℹ️ 參數已變更，請再按一次「偵測並套用馬賽克」以更新預覽。")

# ---- 下載 ----
st.subheader("下載結果")
c1, c2 = st.columns([1, 3])
with c1:
    out_fmt = st.radio("輸出格式", ["PNG", "JPG"], horizontal=True)
with c2:
    stem = os.path.splitext(uploaded.name)[0]
    ext = "png" if out_fmt == "PNG" else "jpg"
    st.download_button(
        f"⬇️ 下載 {out_fmt}",
        data=encode_image(result.image, out_fmt),
        file_name=f"{stem}_mosaic.{ext}",
        mime=f"image/{'png' if ext == 'png' else 'jpeg'}",
        type="primary",
    )
