"""
face_mosaic.py — Automatic Face Mosaic Generator 的核心影像處理模組。

本模組不依賴任何 UI，可被 Streamlit 介面 (app.py)、命令列工具 (cli.py)
或其他程式直接 import 使用。

主要函式
--------
- detect_faces(image)                         -> 偵測人臉，回傳 Bounding Boxes
- apply_mosaic(image, face_bbox, block_size)  -> 對單一人臉區域套用馬賽克
- process_image(image, block_size)            -> 整合偵測與馬賽克，處理整張圖片
- detect_codes(image)                         -> 偵測 QR Code / 一維條碼
  （process_image 也可透過 manual_regions 參數遮蔽使用者手動指定的區域）

隱私保護模式（process_image 的 mode 參數）
------------------------------------------
- "mosaic"：標準馬賽克。
- "secure"：加強馬賽克 —— 依人臉大小自動放大 Block、每個 Block 加隨機雜訊、
            網格隨機位移，降低被深度學習模型「辨識」或「還原」的風險。
- "solid" ：純色遮蔽，完全不保留臉部資訊。

色彩通道說明
------------
OpenCV 讀進來的圖片為 **BGR** 順序。本模組所有函式的輸入 / 輸出皆維持 BGR
（與 cv2 慣例一致）；在計算 Block 平均顏色時，會先明確轉為 RGB 再計算，
最後轉回 BGR 寫回圖片，避免通道順序混淆。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# 常數與型別
# --------------------------------------------------------------------------- #

BBox = Tuple[int, int, int, int]  # (x, y, width, height)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
OUTPUT_FORMATS = {"JPG": ".jpg", "PNG": ".png"}

MIN_BLOCK_SIZE = 2
MAX_BLOCK_SIZE = 100

# 處理模式
MODE_MOSAIC = "mosaic"   # 標準馬賽克
MODE_SECURE = "secure"   # 加強馬賽克（防辨識 / 防還原）
MODE_SOLID = "solid"     # 純色遮蔽（最安全）
MODES = (MODE_MOSAIC, MODE_SECURE, MODE_SOLID)

_FRONTAL_CASCADE = "haarcascade_frontalface_default.xml"
_PROFILE_CASCADE = "haarcascade_profileface.xml"


class FaceMosaicError(Exception):
    """本模組所有自訂例外的基底類別。"""


class ImageLoadError(FaceMosaicError):
    """圖片無法讀取或解碼（檔案損毀、不存在等）。"""


class UnsupportedFormatError(FaceMosaicError):
    """圖片格式不在支援清單 (JPG / JPEG / PNG) 中。"""


# 遮蔽區域的來源種類
KIND_FACE = "face"       # 自動偵測的人臉
KIND_CODE = "code"       # 自動偵測的 QR Code / 條碼
KIND_MANUAL = "manual"   # 使用者手動指定的區域
KIND_LABELS = {KIND_FACE: "人臉", KIND_CODE: "QR Code／條碼", KIND_MANUAL: "手動區域"}


@dataclass
class Region:
    """一個被遮蔽的區域。"""

    kind: str          # KIND_FACE / KIND_CODE / KIND_MANUAL
    bbox: BBox         # 偵測（或使用者輸入）的原始框 (x, y, w, h)
    block_size: int    # 實際使用的 Block Size；純色遮蔽為 0


@dataclass
class ProcessResult:
    """process_image() 的回傳結果。"""

    image: np.ndarray                                    # 處理後的圖片 (BGR)
    regions: List[Region] = field(default_factory=list)  # 所有被遮蔽的區域
    mode: str = "mosaic"                                 # 使用的處理模式

    def _of(self, kind: str) -> List[Region]:
        return [r for r in self.regions if r.kind == kind]

    @property
    def faces(self) -> List[BBox]:
        return [r.bbox for r in self._of(KIND_FACE)]

    @property
    def block_sizes(self) -> List[int]:
        """每張人臉實際使用的 Block Size（順序與 faces 相同）。"""
        return [r.block_size for r in self._of(KIND_FACE)]

    @property
    def codes(self) -> List[BBox]:
        return [r.bbox for r in self._of(KIND_CODE)]

    @property
    def manual(self) -> List[BBox]:
        return [r.bbox for r in self._of(KIND_MANUAL)]

    @property
    def face_count(self) -> int:
        return len(self._of(KIND_FACE))


# --------------------------------------------------------------------------- #
# 圖片讀取 / 輸出
# --------------------------------------------------------------------------- #

def check_extension(filename: str) -> None:
    """檢查副檔名是否為支援的格式，不支援時丟出 UnsupportedFormatError。"""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"不支援的圖片格式「{ext or '(無副檔名)'}」，"
            f"僅支援：{', '.join(SUPPORTED_EXTENSIONS)}"
        )


def _decode(data: bytes) -> np.ndarray:
    """把位元組解碼成 3 通道 BGR 圖片，失敗時丟出 ImageLoadError。"""
    if not data:
        raise ImageLoadError("圖片內容為空，無法讀取。")
    buffer = np.frombuffer(data, dtype=np.uint8)
    # IMREAD_COLOR：一律轉成 3 通道 BGR（PNG 的透明通道 / 灰階圖都會被轉換）
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageLoadError("圖片解碼失敗，檔案可能已損毀或並非有效的圖片。")
    return image


def load_image_from_bytes(data: bytes, filename: str) -> np.ndarray:
    """從記憶體中的位元組（例如網頁上傳的檔案）讀取圖片，回傳 BGR ndarray。"""
    check_extension(filename)
    return _decode(data)


def load_image(path: str) -> np.ndarray:
    """從本機路徑讀取圖片，回傳 BGR ndarray。

    使用 np.fromfile + cv2.imdecode 而非 cv2.imread，
    以支援 Windows 上含中文的檔案路徑。
    """
    check_extension(path)
    if not os.path.isfile(path):
        raise ImageLoadError(f"找不到圖片檔案：{path}")
    try:
        data = np.fromfile(path, dtype=np.uint8).tobytes()
    except OSError as exc:
        raise ImageLoadError(f"無法讀取檔案：{path}（{exc}）") from exc
    return _decode(data)


def encode_image(image: np.ndarray, fmt: str = "PNG", jpg_quality: int = 95) -> bytes:
    """把 BGR 圖片編碼成 JPG 或 PNG 位元組，供下載或存檔使用。"""
    fmt = fmt.upper()
    if fmt == "JPEG":
        fmt = "JPG"
    if fmt not in OUTPUT_FORMATS:
        raise UnsupportedFormatError(f"不支援的輸出格式：{fmt}（僅支援 JPG / PNG）")
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)] if fmt == "JPG" else []
    ok, buffer = cv2.imencode(OUTPUT_FORMATS[fmt], image, params)
    if not ok:
        raise FaceMosaicError("圖片編碼失敗。")
    return buffer.tobytes()


def save_image(image: np.ndarray, path: str) -> None:
    """把 BGR 圖片存到本機（依副檔名決定 JPG / PNG），支援中文路徑。"""
    ext = os.path.splitext(path)[1].lower()
    fmt = "PNG" if ext == ".png" else "JPG" if ext in (".jpg", ".jpeg") else None
    if fmt is None:
        raise UnsupportedFormatError(f"不支援的輸出格式「{ext}」，請使用 .jpg 或 .png")
    with open(path, "wb") as f:
        f.write(encode_image(image, fmt))


# --------------------------------------------------------------------------- #
# 人臉偵測
# --------------------------------------------------------------------------- #

_cascade_cache: dict = {}


def _get_cascade(name: str) -> cv2.CascadeClassifier:
    """載入（並快取）OpenCV 內建的 Haar Cascade 模型。"""
    if name not in _cascade_cache:
        if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
            raise FaceMosaicError(
                "目前安裝的 OpenCV 版本不含 Haar Cascade（OpenCV 5 已移除），"
                "請執行：pip install \"opencv-python>=4.8,<5\""
            )
        path = os.path.join(cv2.data.haarcascades, name)
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise FaceMosaicError(f"無法載入人臉偵測模型：{path}")
        _cascade_cache[name] = cascade
    return _cascade_cache[name]


def _iou(a: BBox, b: BBox) -> float:
    """計算兩個 Bounding Box 的 Intersection over Union。"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _contains(outer: BBox, inner: BBox, ratio: float = 0.8) -> bool:
    """inner 的面積是否有 ratio 以上落在 outer 內。"""
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    w = max(0, min(ox + ow, ix + iw) - max(ox, ix))
    h = max(0, min(oy + oh, iy + ih) - max(oy, iy))
    return iw * ih > 0 and (w * h) / (iw * ih) >= ratio


def _merge_boxes(boxes: Sequence[BBox], iou_threshold: float = 0.3) -> List[BBox]:
    """合併重疊的偵測框（正臉 + 側臉模型可能偵測到同一張臉）。

    由大到小排序，若與已保留的框重疊過多或被包含，就捨棄。
    """
    kept: List[BBox] = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        if all(_iou(box, k) < iou_threshold and not _contains(k, box) for k in kept):
            kept.append(box)
    # 依由上到下、由左到右排序，讓輸出順序穩定、易讀
    return sorted(kept, key=lambda b: (b[1], b[0]))


def detect_faces(
    image: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: Tuple[int, int] = (30, 30),
    detect_profile: bool = True,
) -> List[BBox]:
    """使用 OpenCV Haar Cascade 偵測圖片中的所有人臉。

    Parameters
    ----------
    image : np.ndarray
        BGR 圖片（cv2 預設格式）。也接受灰階圖片。
    scale_factor : float
        每次影像金字塔縮小的比例，越接近 1 越精細但越慢。
    min_neighbors : int
        候選框需要多少個相鄰偵測才算成立；越大越嚴格（誤判少、漏判多）。
    min_size : (int, int)
        最小人臉尺寸（像素）。
    detect_profile : bool
        是否額外使用側臉模型（含左右翻轉），提升側臉的偵測率。

    Returns
    -------
    List[Tuple[int, int, int, int]]
        每張臉的 (x, y, width, height)。沒有偵測到人臉時回傳空 list。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageLoadError("輸入的圖片無效。")

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 直方圖等化：改善光線不均時的偵測效果
    gray = cv2.equalizeHist(gray)
    img_w = gray.shape[1]

    params = dict(scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size)
    boxes: List[BBox] = []

    frontal = _get_cascade(_FRONTAL_CASCADE).detectMultiScale(gray, **params)
    boxes.extend(tuple(map(int, b)) for b in frontal)

    if detect_profile:
        profile = _get_cascade(_PROFILE_CASCADE)
        # 側臉模型只認得單一方向，因此再對水平翻轉的圖片偵測一次
        boxes.extend(tuple(map(int, b)) for b in profile.detectMultiScale(gray, **params))
        flipped = cv2.flip(gray, 1)
        for (x, y, w, h) in profile.detectMultiScale(flipped, **params):
            boxes.append((int(img_w - x - w), int(y), int(w), int(h)))

    return _merge_boxes(boxes)


# --------------------------------------------------------------------------- #
# QR Code / 條碼偵測
# --------------------------------------------------------------------------- #

def _quads_to_boxes(points, image_shape, padding: float) -> List[BBox]:
    """把偵測器回傳的四邊形頂點轉成外接矩形，並向外擴大 padding 比例。"""
    boxes: List[BBox] = []
    if points is None:
        return boxes
    for quad in np.asarray(points, dtype=np.float32).reshape(-1, 4, 2):
        x, y, w, h = cv2.boundingRect(quad)
        if w > 0 and h > 0:
            boxes.append(expand_bbox((x, y, w, h), padding, image_shape))
    return boxes


def detect_codes(image: np.ndarray, padding: float = 0.08) -> List[BBox]:
    """偵測圖片中的 QR Code 與一維條碼，回傳外接框 [(x, y, w, h), ...]。

    使用 OpenCV 內建偵測器（不需額外模型）：
      - cv2.QRCodeDetector / cv2.QRCodeDetectorAruco：QR Code（支援多個）
      - cv2.barcode.BarcodeDetector：EAN-13、EAN-8、UPC-A、UPC-E 等一維條碼

    只做「定位」，**不解碼、不保存條碼內容**，避免程式本身接觸敏感資訊。
    padding 預設向外擴大 8%，確保靜區 (quiet zone) 與邊緣模組也被覆蓋。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageLoadError("輸入的圖片無效。")

    boxes: List[BBox] = []
    detectors = [cv2.QRCodeDetector()]
    if hasattr(cv2, "QRCodeDetectorAruco"):
        detectors.append(cv2.QRCodeDetectorAruco())  # 對傾斜、部分遮擋較穩定
    for det in detectors:
        try:
            ok, pts = det.detectMulti(image)
            if ok:
                boxes += _quads_to_boxes(pts, image.shape, padding)
        except cv2.error:
            pass  # 個別偵測器失敗不影響其他偵測器

    if hasattr(cv2, "barcode"):
        boxes += _detect_barcodes(image, padding)

    return _union_overlapping(boxes)


def _detect_barcodes(image: np.ndarray, padding: float) -> List[BBox]:
    """一維條碼偵測（多尺度）。

    cv2.barcode 的定位器對條碼大小很敏感：太大或邊緣太銳利時容易漏偵測。
    因此在多個縮放比例（影像金字塔）與輕微模糊的版本上各偵測一次，再把座標換算回原圖。
    """
    detector = cv2.barcode.BarcodeDetector()
    img_h, img_w = image.shape[:2]
    scales = [1.0, 0.5, 0.25]
    if max(img_h, img_w) <= 2000:
        scales.append(2.0)  # 細條碼放大後較容易定位
    boxes: List[BBox] = []
    for scale in scales:
        if scale == 1.0:
            scaled = image
        else:
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            scaled = cv2.resize(image, None, fx=scale, fy=scale, interpolation=interp)
        if min(scaled.shape[:2]) < 32:
            continue
        for src in (scaled, cv2.GaussianBlur(scaled, (3, 3), 0)):
            try:
                ok, pts = detector.detect(src)
            except cv2.error:
                continue
            if ok and pts is not None:
                boxes += _quads_to_boxes(np.asarray(pts, np.float32) / scale, image.shape, padding)
    return boxes


def _union_overlapping(boxes: Sequence[BBox]) -> List[BBox]:
    """把所有互相重疊的框合併成外接大框。

    同一個條碼可能在不同尺度被偵測成好幾段；遮蔽時寧可多遮，不可少遮，所以取聯集。
    """
    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                if (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
                        and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]):
                    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
                    x2 = max(a[0] + a[2], b[0] + b[2])
                    y2 = max(a[1] + a[3], b[1] + b[3])
                    merged[i] = [x1, y1, x2 - x1, y2 - y1]
                    del merged[j]
                    changed = True
                    break
            if changed:
                break
    return sorted((tuple(int(v) for v in b) for b in merged), key=lambda b: (b[1], b[0]))


# --------------------------------------------------------------------------- #
# 馬賽克處理
# --------------------------------------------------------------------------- #

def _clip_bbox(face_bbox: BBox, image_shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    """把 Bounding Box 限制在圖片範圍內，回傳 (x1, y1, x2, y2)。"""
    img_h, img_w = image_shape[:2]
    x, y, w, h = (int(v) for v in face_bbox)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)
    return x1, y1, x2, y2


def expand_bbox(face_bbox: BBox, padding: float, image_shape: Tuple[int, ...]) -> BBox:
    """依比例向外擴大 Bounding Box（例如 0.1 = 四邊各擴大 10%），並裁切至圖片範圍內。

    Haar Cascade 的框通常只涵蓋五官，適度擴大可一併遮住額頭、下巴與耳朵。
    """
    x, y, w, h = face_bbox
    dx, dy = int(round(w * padding)), int(round(h * padding))
    x1, y1, x2, y2 = _clip_bbox((x - dx, y - dy, w + 2 * dx, h + 2 * dy), image_shape)
    return x1, y1, x2 - x1, y2 - y1


def apply_mosaic(
    image: np.ndarray,
    face_bbox: BBox,
    block_size: int,
    noise: float = 0.0,
    random_offset: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """對圖片中單一人臉區域套用馬賽克（像素化）效果。

    步驟：
      1. 依 face_bbox 擷取人臉區域 (ROI)。
      2. 將 ROI 由 BGR 轉為 RGB。
      3. 以 block_size x block_size 切成多個 Block（邊緣不足一格的 Block 照樣處理）。
      4. 用 NumPy 計算每個 Block 內所有 Pixels 的平均 RGB 顏色，並以該顏色填滿 Block。
      5. 轉回 BGR，寫回圖片中對應位置。

    Parameters
    ----------
    image : np.ndarray
        BGR 圖片。函式不會修改原圖，而是回傳一份新的副本。
    face_bbox : (x, y, width, height)
        人臉的 Bounding Box；超出圖片的部分會自動裁切。
    block_size : int
        每個馬賽克方塊的邊長（像素）。越大越模糊。
    noise : float, optional（防還原 / 防辨識）
        每個 Block 的平均色再加上標準差為 noise 的隨機雜訊（0–255 色階）。
        讓輸出不再是精確的平均值，干擾以平均色比對身分的攻擊。0 = 不加。
    random_offset : bool, optional（防還原 / 防辨識）
        隨機位移馬賽克網格的起點，使攻擊者無法得知 Block 的確切邊界。
    rng : np.random.Generator, optional
        亂數產生器；預設使用作業系統熵來源初始化（每次結果不同、不可預測）。

    Returns
    -------
    np.ndarray
        已套用馬賽克的新圖片（BGR）。人臉區域以外的像素與原圖完全相同。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageLoadError("輸入的圖片無效。")
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("block_size 必須是正整數。")
    if noise < 0:
        raise ValueError("noise 不可為負數。")

    output = image.copy()
    x1, y1, x2, y2 = _clip_bbox(face_bbox, image.shape)
    if x2 <= x1 or y2 <= y1:
        return output  # Bounding Box 完全在圖片外，不做任何處理

    if (noise > 0 or random_offset) and rng is None:
        rng = np.random.default_rng()  # 由作業系統熵來源初始化

    roi = output[y1:y2, x1:x2]
    is_color = roi.ndim == 3 and roi.shape[2] == 3

    # 明確轉為 RGB 後再計算平均色，避免 BGR / RGB 混淆
    work = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB) if is_color else roi.copy()
    # 用 float64 計算平均，避免 uint8 加總時溢位
    work_f = work.astype(np.float64)

    roi_h, roi_w = work.shape[:2]
    # 網格起點：一般為 0；隨機位移時往左上偏移 0 ~ block_size-1，第一排/列 Block 會變窄
    off_y = int(rng.integers(0, block_size)) if random_offset else 0
    off_x = int(rng.integers(0, block_size)) if random_offset else 0

    for gy in range(-off_y, roi_h, block_size):
        y0, y1b = max(gy, 0), min(gy + block_size, roi_h)
        for gx in range(-off_x, roi_w, block_size):
            x0, x1b = max(gx, 0), min(gx + block_size, roi_w)
            block = work_f[y0:y1b, x0:x1b]
            # 對 (高, 寬) 兩軸取平均 -> 得到該 Block 的平均 (R, G, B)
            mean_color = block.mean(axis=(0, 1))
            if noise > 0:
                mean_color = mean_color + rng.normal(0.0, noise, size=np.shape(mean_color))
            work[y0:y1b, x0:x1b] = np.clip(np.round(mean_color), 0, 255).astype(np.uint8)

    output[y1:y2, x1:x2] = cv2.cvtColor(work, cv2.COLOR_RGB2BGR) if is_color else work
    return output


def apply_solid_fill(image: np.ndarray, face_bbox: BBox,
                     color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """用單一純色（BGR）完全覆蓋人臉區域。

    不保留任何臉部資訊（連平均膚色都不保留），是唯一能保證無法還原或辨識的方式。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageLoadError("輸入的圖片無效。")
    output = image.copy()
    x1, y1, x2, y2 = _clip_bbox(face_bbox, image.shape)
    if x2 > x1 and y2 > y1:
        output[y1:y2, x1:x2] = color if output.ndim == 3 else color[0]
    return output


def secure_block_size(face_bbox: BBox, block_size: int, max_blocks: int) -> int:
    """依人臉大小計算「安全」的 Block Size。

    固定像素的 Block 對大臉而言太細（例如 400px 的臉用 15px Block 會有 27x27 格，
    輪廓仍清楚）。此函式保證人臉的長邊最多只被切成 max_blocks 格，
    且不小於使用者設定的 block_size。
    """
    if max_blocks < 1:
        raise ValueError("max_blocks 必須 >= 1")
    _, _, w, h = face_bbox
    return max(int(block_size), int(np.ceil(max(w, h) / max_blocks)))


def _obscure(image: np.ndarray, bbox: BBox, mode: str, block_size: int, max_blocks: int,
             noise: float, fill_color: Tuple[int, int, int],
             rng: np.random.Generator | None, force_secure_size: bool = False):
    """依模式遮蔽單一區域，回傳 (新圖片, 實際使用的 Block Size)。"""
    if mode == MODE_SOLID:
        return apply_solid_fill(image, bbox, fill_color), 0
    if mode == MODE_SECURE:
        size = secure_block_size(bbox, block_size, max_blocks)
        return apply_mosaic(image, bbox, size, noise=noise, random_offset=True, rng=rng), size
    size = secure_block_size(bbox, block_size, max_blocks) if force_secure_size else int(block_size)
    return apply_mosaic(image, bbox, size), size


def process_image(
    image: np.ndarray,
    block_size: int,
    padding: float = 0.0,
    faces: Sequence[BBox] | None = None,
    mode: str = MODE_MOSAIC,
    max_blocks: int = 6,
    noise: float = 12.0,
    fill_color: Tuple[int, int, int] = (0, 0, 0),
    rng: np.random.Generator | None = None,
    detect_codes_enabled: bool = False,
    codes: Sequence[BBox] | None = None,
    manual_regions: Sequence[BBox] = (),
    **detect_kwargs,
) -> ProcessResult:
    """整合偵測與遮蔽：對所有人臉（以及選擇性的 QR Code／條碼、手動區域）套用馬賽克。

    Parameters
    ----------
    image : np.ndarray
        原始 BGR 圖片（不會被修改）。
    block_size : int
        馬賽克方塊大小。
    padding : float
        人臉 Bounding Box 向外擴大的比例（0 = 不擴大）。只套用在人臉上。
    faces : list of BBox, optional
        已知的人臉位置；若提供則跳過人臉偵測（可用來重用結果或排除誤判）。
    mode : str
        "mosaic" — 標準馬賽克（固定 block_size，平均色，可重現）。
        "secure" — 加強馬賽克：依區域大小放大 Block（長邊最多 max_blocks 格）
                   + 每個 Block 加隨機雜訊 + 網格隨機位移，降低被辨識的風險。
        "solid"  — 純色遮蔽，完全不保留資訊。
    max_blocks : int
        "secure" 模式下，區域長邊最多切成幾格（越小越安全）。
    noise : float
        "secure" 模式下每個 Block 的雜訊強度（標準差，0–255 色階）。
    fill_color : (B, G, R)
        "solid" 模式的填色。
    detect_codes_enabled : bool
        是否自動偵測並遮蔽 QR Code／條碼。
    codes : list of BBox, optional
        已知的條碼位置；若提供則跳過條碼偵測。
    manual_regions : list of BBox
        使用者手動指定要遮蔽的區域（車牌、文件、名牌、漏偵測的臉…）。
    **detect_kwargs
        傳給 detect_faces() 的參數（scale_factor、min_neighbors、min_size…）。

    Returns
    -------
    ProcessResult
        .image：處理後的圖片；.regions：所有遮蔽區域（含種類與實際 Block Size）；
        .faces / .codes / .manual：各類區域的框；.block_sizes：每張臉的 Block Size。
        沒有任何區域時，.image 為原圖的副本。
    """
    if mode not in MODES:
        raise ValueError(f"未知的處理模式：{mode}（可用：{', '.join(MODES)}）")
    if faces is None:
        faces = detect_faces(image, **detect_kwargs)
    if codes is None:
        codes = detect_codes(image) if detect_codes_enabled else []
    if mode == MODE_SECURE and rng is None:
        rng = np.random.default_rng()

    jobs: List[Tuple[str, BBox, BBox]] = []  # (種類, 原始框, 實際遮蔽框)
    for bbox in faces:
        target = expand_bbox(bbox, padding, image.shape) if padding > 0 else bbox
        jobs.append((KIND_FACE, tuple(bbox), target))
    for bbox in codes:
        jobs.append((KIND_CODE, tuple(bbox), bbox))
    for bbox in manual_regions:
        x1, y1, x2, y2 = _clip_bbox(bbox, image.shape)
        if x2 > x1 and y2 > y1:  # 忽略無效或完全在圖片外的手動區域
            jobs.append((KIND_MANUAL, tuple(int(v) for v in bbox), (x1, y1, x2 - x1, y2 - y1)))

    result = image.copy()
    regions: List[Region] = []
    for kind, original, target in jobs:
        # 條碼即使在標準模式也強制使用足夠大的 Block，確保馬賽克後無法被掃描
        result, size = _obscure(result, target, mode, block_size, max_blocks, noise,
                                fill_color, rng, force_secure_size=(kind == KIND_CODE))
        regions.append(Region(kind=kind, bbox=original, block_size=size))

    return ProcessResult(image=result, regions=regions, mode=mode)


# 預覽框顏色 (BGR)：人臉綠、條碼藍、手動紅
BOX_COLORS = {KIND_FACE: (0, 200, 0), KIND_CODE: (255, 120, 0), KIND_MANUAL: (0, 0, 255)}
_BOX_PREFIX = {KIND_FACE: "F", KIND_CODE: "Q", KIND_MANUAL: "M"}


def draw_face_boxes(image: np.ndarray, faces: Sequence[BBox],
                    color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2,
                    prefix: str = "#") -> np.ndarray:
    """在圖片副本上畫出框與編號（僅供預覽，不影響實際輸出）。"""
    canvas = image.copy()
    for i, (x, y, w, h) in enumerate(faces, start=1):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(canvas, f"{prefix}{i}", (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return canvas


def draw_regions(image: np.ndarray, boxes_by_kind: dict) -> np.ndarray:
    """依種類以不同顏色畫出多組框：{KIND_FACE: [...], KIND_CODE: [...], KIND_MANUAL: [...]}。

    編號前綴：F = 人臉、Q = QR Code／條碼、M = 手動區域。
    """
    canvas = image
    for kind, boxes in boxes_by_kind.items():
        if boxes:
            canvas = draw_face_boxes(canvas, boxes, BOX_COLORS[kind], prefix=_BOX_PREFIX[kind])
    return canvas if canvas is not image else image.copy()


def draw_grid(image: np.ndarray, step: int = 100) -> np.ndarray:
    """在圖片副本上畫座標格線與刻度，方便使用者找出手動區域的 x、y 座標。"""
    h, w = image.shape[:2]
    overlay = image.copy()
    for x in range(0, w, step):
        cv2.line(overlay, (x, 0), (x, h), (255, 255, 255), 1)
    for y in range(0, h, step):
        cv2.line(overlay, (0, y), (w, y), (255, 255, 255), 1)
    canvas = cv2.addWeighted(overlay, 0.5, image, 0.5, 0)

    scale = max(0.45, min(w, h) / 900)          # 依圖片大小調整字體
    thick = max(1, int(round(scale * 2)))

    def label(text, org):
        # 先畫黑色粗描邊再畫黃字，任何背景上都看得清楚
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), thick, cv2.LINE_AA)

    text_h = int(22 * scale) + 4
    for x in range(step, w, step):
        label(str(x), (x + 3, text_h))
    for y in range(step, h, step):
        label(str(y), (3, y - 4))
    return canvas
