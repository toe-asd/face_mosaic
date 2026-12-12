"""
report.py — 報告用的輸出：comparison.png、cipher_analysis.png 與 PSNR。

只用 OpenCV 畫圖（不需要 matplotlib），所以圖上的文字是英文。
"""

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .aes import aes_gcm_encrypt, derive_key

BBox = Tuple[int, int, int, int]
_INK = (30, 30, 30)
_MUTED = (90, 90, 90)
_BLUE = (200, 110, 70)      # BGR
_ORANGE = (50, 120, 220)    # BGR


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """計算兩張影像的 PSNR（dB）；完全相同時回傳 inf。"""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def face_psnr(original: np.ndarray, restored: np.ndarray, faces: Sequence[BBox]) -> List[float]:
    """【解密報告】逐張計算還原臉部與原圖臉部的 PSNR。"""
    if original.shape != restored.shape:
        raise ValueError("原圖與還原圖尺寸不同，無法計算 PSNR。")
    return [psnr(original[y:y + h, x:x + w], restored[y:y + h, x:x + w]) for (x, y, w, h) in faces]


def _label(img: np.ndarray, text: str) -> np.ndarray:
    """在圖片上方加一條白底標題列。"""
    bar = np.full((40, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, _INK, 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def comparison_image(original: np.ndarray, mosaic_only: np.ndarray, protected: np.ndarray) -> np.ndarray:
    """【報告輸出 1】原圖 | 加密後（馬賽克＋LSB）| 加密圖與純馬賽克圖的差異 × 50，三張並排（BGR）。"""
    diff = np.abs(protected.astype(np.int16) - mosaic_only.astype(np.int16)) * 50
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    gap = np.full((original.shape[0] + 40, 10, 3), 255, np.uint8)
    return np.hstack([
        _label(original, "Original"), gap,
        _label(protected, "Encrypted (mosaic + LSB)"), gap,
        _label(diff, "|Encrypted - Mosaic| x 50"),
    ])


def _draw_hist(canvas, x0, y0, w, h, data: bytes, color, title):
    """在 canvas 上畫 256 格的 byte 直方圖。"""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (200, 200, 200), 1)
    hist = np.bincount(np.frombuffer(data, np.uint8), minlength=256).astype(np.float64)
    top = hist.max() or 1.0
    bw = w / 256
    for i, v in enumerate(hist):
        bh = int(v / top * (h - 10))
        cv2.rectangle(canvas, (int(x0 + i * bw), y0 + h - bh), (int(x0 + (i + 1) * bw), y0 + h), color, -1)
    cv2.putText(canvas, title, (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _INK, 1, cv2.LINE_AA)
    cv2.putText(canvas, "0", (x0, y0 + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, "255", (x0 + w - 30, y0 + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _MUTED, 1, cv2.LINE_AA)


def one_char_variant(password: str) -> str:
    """把密碼的最後一個字元換成相鄰的字元，用來示範金鑰敏感度。"""
    return password[:-1] + chr(ord(password[-1]) ^ 1)


def cipher_analysis_image(plaintext: bytes, ciphertext: bytes, password: str, salt: bytes,
                          nonce: bytes) -> np.ndarray:
    """【報告輸出 2】AES-256-GCM 加密特性圖（BGR）：
    上：明文與密文的 byte 直方圖（密文應接近均勻分布）；
    下：密碼只差一個字元時，兩份密文前 200 個 byte 的折線圖（金鑰敏感度：密文完全不同）。"""
    W, H = 1400, 820
    canvas = np.full((H, W, 3), 255, np.uint8)
    _draw_hist(canvas, 60, 60, 600, 280, plaintext, _BLUE, "Plaintext bytes (compressed face)")
    _draw_hist(canvas, 740, 60, 600, 280, ciphertext, _ORANGE, "Ciphertext bytes (AES-256-GCM)")

    other = aes_gcm_encrypt(derive_key(one_char_variant(password), salt), nonce, plaintext, b"")
    mine = aes_gcm_encrypt(derive_key(password, salt), nonce, plaintext, b"")
    ka = np.frombuffer(mine[:200], np.uint8)
    kb = np.frombuffer(other[:200], np.uint8)
    n = min(len(ka), len(kb))

    px, py, pw, ph = 60, 450, 1280, 300
    cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (200, 200, 200), 1)
    for ks, color in ((ka, _BLUE), (kb, _ORANGE)):
        pts = np.array([[px + int(i / max(n - 1, 1) * pw), py + ph - int(v / 255 * ph)]
                        for i, v in enumerate(ks[:n])], np.int32)
        cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)
    a_all, b_all = np.frombuffer(mine, np.uint8), np.frombuffer(other, np.uint8)
    diff = float(np.mean(a_all != b_all)) * 100
    cv2.putText(canvas, f"Key sensitivity: ciphertext (first {n} bytes), passwords differ by ONE character",
                (px, py - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _INK, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"blue = original password   orange = 1-char change   "
                        f"different bytes: {diff:.2f}% of {len(a_all):,}",
                (px, py - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _MUTED, 1, cv2.LINE_AA)
    return canvas
