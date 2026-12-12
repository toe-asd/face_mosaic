"""
pipeline.py — 加密與還原的整合流程（對應加密步驟 1～9、解密步驟 1～4）。

人臉偵測與馬賽克直接重用 face_mosaic.py 的 detect_faces、apply_mosaic，
所以和網頁版、命令列版的偵測結果一致（正臉＋側臉）。
所有影像都是 OpenCV 的 BGR 陣列；LSB 的 R→G→B 寫入順序由 stego.py 處理。
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import face_mosaic as fm

from .aes import NONCE_LEN, SALT_LEN, aes_gcm_decrypt, aes_gcm_encrypt, derive_key
from .container import build_header, pack, unpack
from .errors import FaceCryptError, NoFaceError
from .stego import choose_lsb_bits, embed_lsb, extract_lsb, lsb_capacity

BBox = Tuple[int, int, int, int]
JPEG_QUALITY = 90
MIN_BLOCK = 16


@dataclass
class ProtectResult:
    """protect_image 的結果。image 是最後要輸出的圖；其餘欄位供報告與測試使用。"""
    image: np.ndarray            # 打完馬賽克並嵌入 LSB 的圖（BGR）
    mosaic_only: np.ndarray      # 只打馬賽克、尚未嵌入 LSB 的圖（BGR）
    faces: List[BBox]
    lsb_bits: int
    payload_size: int
    capacity: int
    plaintext: bytes             # 壓縮後的原臉（加密前）
    ciphertext: bytes            # AES-256-GCM 密文（含 16 bytes 驗證標籤）
    salt: bytes
    nonce: bytes


@dataclass
class RestoreResult:
    """restore_image 的結果。"""
    image: np.ndarray            # 原臉貼回後的圖（BGR）
    faces: List[BBox]


# ---------------------------------------------------------------------------
# 步驟 1、9：讀寫檔案
# ---------------------------------------------------------------------------
def load_image(path: str) -> np.ndarray:
    """【加密步驟 1／解密步驟 1】讀取圖片（8-bit、3 通道 BGR）。錯誤統一轉成 FaceCryptError。"""
    try:
        return fm.load_image(path)
    except fm.FaceMosaicError as e:
        raise FaceCryptError(str(e)) from None


def require_png(path: str) -> None:
    """【加密步驟 9】輸出必須是 PNG：JPEG 是有損壓縮，會改動最低位元，破壞 LSB 中藏的資料。"""
    if os.path.splitext(path)[1].lower() != ".png":
        raise FaceCryptError(
            f"輸出檔必須是 .png（目前是「{path}」）。"
            "JPEG 等有損格式會改動像素的最低位元（LSB），藏入的加密資料會被破壞而無法還原。"
        )


def save_png(path: str, bgr: np.ndarray) -> None:
    """【加密步驟 9／解密步驟 4】把結果存成 PNG。"""
    require_png(path)
    try:
        fm.save_image(bgr, path)
    except fm.FaceMosaicError as e:
        raise FaceCryptError(str(e)) from None


# ---------------------------------------------------------------------------
# 步驟 3：複本 A（壓縮原臉）與複本 B（馬賽克）
# ---------------------------------------------------------------------------
def compress_face(roi: np.ndarray, lossless: bool = False) -> bytes:
    """【加密步驟 3 複本 A】把一張原臉壓縮成 bytes：預設 JPEG 品質 90；lossless=True 時用 PNG 無損壓縮。"""
    if lossless:
        ok, buf = cv2.imencode(".png", roi, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    else:
        ok, buf = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise FaceCryptError("臉部影像壓縮失敗。")
    return buf.tobytes()


def decompress_face(data: bytes) -> np.ndarray:
    """【解密步驟 4】把壓縮後的 bytes 解回臉部影像（BGR）。"""
    roi = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if roi is None:
        raise FaceCryptError("臉部資料解壓縮失敗，資料可能已損毀。")
    return roi


def mosaic_block_size(face_w: int, block_size: Optional[int] = None) -> int:
    """【加密步驟 3 複本 B】區塊大小：有指定就用指定值，否則為 max(16, 臉寬 // 10)。"""
    if block_size is not None:
        if block_size < 1:
            raise FaceCryptError("馬賽克區塊大小必須是正整數。")
        return int(block_size)
    return max(MIN_BLOCK, face_w // 10)


# ---------------------------------------------------------------------------
# 加密流程
# ---------------------------------------------------------------------------
def protect_image(
    image: np.ndarray,
    password: str,
    lossless: bool = False,
    block_size: Optional[int] = None,
    faces: Optional[Sequence[BBox]] = None,
    detect_profile: bool = True,
) -> ProtectResult:
    """【加密步驟 2～8】在記憶體中完成整個加密流程，不讀寫檔案。
    faces 有給時跳過偵測（測試或手動指定用）；沒給時用 face_mosaic.detect_faces。"""
    if faces is None:                                                   # 步驟 2
        faces = fm.detect_faces(image, detect_profile=detect_profile)
    faces = [tuple(int(v) for v in f) for f in faces]
    if not faces:
        raise NoFaceError("沒有偵測到人臉，未產生任何檔案。可換一張正臉較清楚的照片再試。")

    face_bytes = [compress_face(image[y:y + h, x:x + w], lossless) for (x, y, w, h) in faces]  # 步驟 3 A
    mosaic = image
    for (x, y, w, h) in faces:                                          # 步驟 3 B
        mosaic = fm.apply_mosaic(mosaic, (x, y, w, h), mosaic_block_size(w, block_size))

    salt, nonce = os.urandom(SALT_LEN), os.urandom(NONCE_LEN)          # 步驟 4：每次都用新的
    key = derive_key(password, salt)
    plaintext = b"".join(face_bytes)                                    # 先壓縮
    header = build_header(faces, [len(b) for b in face_bytes], salt, nonce)
    ciphertext = aes_gcm_encrypt(key, nonce, plaintext, header)         # 步驟 5：再加密（表頭當 AAD）
    payload = pack(header, ciphertext)                                  # 步驟 6

    bits = choose_lsb_bits(image.shape, len(payload))                   # 步驟 7
    protected = embed_lsb(mosaic, payload, bits)                        # 步驟 8（最後一步）
    return ProtectResult(protected, mosaic, faces, bits, len(payload),
                         lsb_capacity(image.shape, bits), plaintext, ciphertext, salt, nonce)


def encrypt(input_path: str, output_path: str, password: str, **kwargs) -> ProtectResult:
    """【加密流程 1～9】讀檔 → protect_image → 存成 PNG。輸出檔名先檢查，避免白做工。"""
    require_png(output_path)
    result = protect_image(load_image(input_path), password, **kwargs)
    save_png(output_path, result.image)
    return result


# ---------------------------------------------------------------------------
# 解密流程
# ---------------------------------------------------------------------------
def restore_image(image: np.ndarray, password: str) -> RestoreResult:
    """【解密步驟 1～4】讀 LSB → 檢查 magic → 推導金鑰 → AES-256-GCM 驗證並解密（失敗就停止）
    → 解壓縮並把原臉貼回。"""
    box = unpack(extract_lsb(image))                                    # 步驟 1、2
    key = derive_key(password, box.salt)                                # 步驟 3
    plaintext = aes_gcm_decrypt(key, box.nonce, box.ciphertext, box.header)  # 驗證失敗會直接丟出例外

    restored = image.copy()                                             # 步驟 4
    h_img, w_img = image.shape[:2]
    pos = 0
    for (x, y, w, h), ln in zip(box.faces, box.lengths):
        face = decompress_face(plaintext[pos:pos + ln])
        pos += ln
        if face.shape[:2] != (h, w) or x + w > w_img or y + h > h_img:
            raise FaceCryptError("還原的臉部尺寸與紀錄不符，資料可能已損毀。")
        restored[y:y + h, x:x + w] = face
    return RestoreResult(restored, list(box.faces))


def decrypt(input_path: str, output_path: str, password: str) -> RestoreResult:
    """【解密流程】讀檔 → restore_image → 存檔。驗證失敗時不會產生任何輸出檔。"""
    require_png(output_path)
    result = restore_image(load_image(input_path), password)
    save_png(output_path, result.image)
    return result
