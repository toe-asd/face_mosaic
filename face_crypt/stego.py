"""
stego.py — LSB 隱寫（對應加密步驟 7、8；解密步驟 1）。

輸入輸出都是 OpenCV 的 BGR 陣列，但寫入順序依規格為「逐列、逐像素、R→G→B」。
第一個像素 R 通道的最低 2 位元記錄每通道使用的 LSB 位元數（1 或 2），資料從第一個像素的 G 通道開始寫。
"""

import numpy as np

from .errors import CapacityError, NoHiddenDataError

LSB_CHOICES = (1, 2)


def _rgb_flat(bgr: np.ndarray) -> np.ndarray:
    """把 BGR 圖轉成 RGB 並攤平：順序剛好是 逐列 → 逐像素 → R、G、B。"""
    return np.ascontiguousarray(bgr[..., ::-1]).reshape(-1)


def lsb_capacity(shape, bits: int) -> int:
    """【加密步驟 7】可用容量（bytes）= 寬 × 高 × 3 × 每通道 LSB 位元數 ÷ 8，
    再扣掉第一個像素用來記錄設定的 R 通道。"""
    h, w = shape[:2]
    return (h * w * 3 - 1) * bits // 8


def choose_lsb_bits(shape, payload_len: int) -> int:
    """【加密步驟 7】預設每通道 1 個 LSB；不夠就改用 2 個；仍不夠就報錯並顯示需要與可用的大小。"""
    for bits in LSB_CHOICES:
        if payload_len <= lsb_capacity(shape, bits):
            return bits
    raise CapacityError(
        f"圖片容量不足：需要 {payload_len:,} bytes，但每通道使用 2 個 LSB 時最多只能藏 "
        f"{lsb_capacity(shape, 2):,} bytes。請使用解析度更高的圖片，或不要使用無損壓縮。"
    )


def embed_lsb(bgr: np.ndarray, payload: bytes, bits: int) -> np.ndarray:
    """【加密步驟 8】把資料寫進圖片的 LSB，回傳新的 BGR 陣列（不修改輸入）。這必須是加密流程的最後一步。"""
    if bits not in LSB_CHOICES:
        raise ValueError("bits 只能是 1 或 2")
    flat = _rgb_flat(bgr).copy()
    flat[0] = (flat[0] & 0b11111100) | bits                 # 記錄 LSB 位元數

    data_bits = np.unpackbits(np.frombuffer(payload, np.uint8))   # 每個 byte 由高位到低位
    pad = (-len(data_bits)) % bits
    if pad:
        data_bits = np.concatenate([data_bits, np.zeros(pad, np.uint8)])
    groups = data_bits.reshape(-1, bits)
    values = np.zeros(len(groups), np.uint8)
    for i in range(bits):                                     # 每 bits 個位元組合成一個值
        values = (values << 1) | groups[:, i]
    if len(values) > flat.size - 1:
        raise CapacityError("圖片容量不足，無法嵌入資料。")
    keep = np.uint8((0xFF << bits) & 0xFF)
    flat[1:1 + len(values)] = (flat[1:1 + len(values)] & keep) | values
    return np.ascontiguousarray(flat.reshape(bgr.shape)[..., ::-1])


def extract_lsb(bgr: np.ndarray) -> bytes:
    """【解密步驟 1】讀出第一個像素記錄的 LSB 位元數，再依同樣順序讀出所有 LSB，組回 bytes。"""
    flat = _rgb_flat(bgr)
    bits = int(flat[0] & 0b11)
    if bits not in LSB_CHOICES:
        raise NoHiddenDataError("此圖片沒有藏入資料（LSB 位元數設定無效）。")
    vals = flat[1:]
    groups = np.stack([(vals >> (bits - 1 - i)) & 1 for i in range(bits)], axis=1).reshape(-1)
    usable = len(groups) - len(groups) % 8
    return np.packbits(groups[:usable]).tobytes()
