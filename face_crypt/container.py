"""
container.py — 藏入資料的打包格式（對應加密步驟 6；解密步驟 2）。

格式（多 byte 數值一律 big-endian）：
  ┌─ 表頭（AAD：不加密，但由 AES-GCM 一起驗證）────────────────────────────┐
  │ magic(4) = b"FENC" | version(1) = 3 | n(1)                                 │
  │ n × [x, y, w, h（各 2 bytes）+ 壓縮後長度（4 bytes）]                      │
  │ salt(16) | nonce(12) | 密文長度(4)                                         │
  └────────────────────────────────────────────────────────────────────────────┘
  密文（含最後 16 bytes 的 GCM 驗證標籤）

version 2 是舊的混沌加密格式，已不再支援。
"""

import struct
from dataclasses import dataclass
from typing import List, Tuple

from .aes import NONCE_LEN, SALT_LEN, TAG_LEN
from .errors import FaceCryptError, NoHiddenDataError

MAGIC = b"FENC"
VERSION = 3          # 3 = AES-256-GCM
LEGACY_CHAOS_VERSION = 2

BBox = Tuple[int, int, int, int]


@dataclass
class Container:
    """解析後的藏入資料。header 是表頭原始 bytes（解密時當作 AAD）；ciphertext 含 GCM 標籤。"""
    faces: List[BBox]
    lengths: List[int]
    salt: bytes
    nonce: bytes
    header: bytes
    ciphertext: bytes


def build_header(faces, lengths, salt: bytes, nonce: bytes) -> bytes:
    """【加密步驟 6】建立表頭。密文長度 = 明文長度 + 16（GCM 標籤），加密前就能確定。"""
    if len(faces) > 255:
        raise FaceCryptError("人臉超過 255 張，超出格式上限。")
    if len(faces) != len(lengths):
        raise FaceCryptError("人臉數量與資料長度數量不一致。")
    if len(salt) != SALT_LEN or len(nonce) != NONCE_LEN:
        raise FaceCryptError("salt 或 nonce 長度不正確。")
    head = bytearray(MAGIC + struct.pack(">BB", VERSION, len(faces)))
    for (x, y, w, h), n in zip(faces, lengths):
        if min(x, y, w, h) < 0 or max(x, y, w, h) > 0xFFFF:
            raise FaceCryptError("人臉座標超出 0～65535，超出格式上限。")
        head += struct.pack(">HHHHI", x, y, w, h, n)
    head += salt + nonce + struct.pack(">I", sum(lengths) + TAG_LEN)
    return bytes(head)


def pack(header: bytes, ciphertext: bytes) -> bytes:
    """【加密步驟 6】表頭 + 密文（含 GCM 標籤），並檢查長度與表頭記錄一致。"""
    (ct_len,) = struct.unpack(">I", header[-4:])
    if ct_len != len(ciphertext):
        raise FaceCryptError("密文長度與表頭記錄不一致。")
    return header + ciphertext


def unpack(blob: bytes) -> Container:
    """【解密步驟 2】解析打包資料。magic 不符時回報「此圖片沒有藏入資料」。
    這裡只解析、不驗證；驗證在 AES-GCM 解密時一起完成（表頭被改也會失敗）。"""
    if len(blob) < 6 or blob[:4] != MAGIC:
        raise NoHiddenDataError(
            "此圖片沒有藏入資料（找不到 FENC 標記）。圖片可能不是用本工具加密，或已被轉檔、壓縮。"
        )
    version, n = struct.unpack(">BB", blob[4:6])
    if version == LEGACY_CHAOS_VERSION:
        raise FaceCryptError("這張圖是舊版（混沌加密）格式，目前版本已改用 AES-256-GCM，無法還原。")
    if version != VERSION:
        raise FaceCryptError(f"不支援的資料版本：{version}（本工具只支援版本 {VERSION}）。")
    pos = 6
    faces, lengths = [], []
    try:
        for _ in range(n):
            x, y, w, h, ln = struct.unpack(">HHHHI", blob[pos:pos + 12])
            faces.append((x, y, w, h))
            lengths.append(ln)
            pos += 12
        salt = blob[pos:pos + SALT_LEN]
        pos += SALT_LEN
        nonce = blob[pos:pos + NONCE_LEN]
        pos += NONCE_LEN
        (ct_len,) = struct.unpack(">I", blob[pos:pos + 4])
        pos += 4
    except struct.error:
        raise FaceCryptError("藏入的資料不完整，圖片可能已被修改。") from None
    end = pos + ct_len
    if (len(salt) != SALT_LEN or len(nonce) != NONCE_LEN or end > len(blob)
            or sum(lengths) + TAG_LEN != ct_len):
        raise FaceCryptError("藏入的資料不完整或長度不符，圖片可能已被修改。")
    return Container(faces, lengths, salt, nonce, blob[:pos], blob[pos:end])
