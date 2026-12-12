"""
face_crypt — 人臉馬賽克加密與還原（AES-256-GCM + LSB 隱寫）。

原本的臉以 AES-256-GCM 加密後，用 LSB 隱寫藏進打好馬賽克的圖片；只有知道密碼的人能還原。
注意：LSB 隱寫無法抵抗 JPEG 壓縮、縮放或社群平台的重新壓縮，必須以 PNG 原檔傳遞。

模組分工：
  errors.py     例外類別
  aes.py        金鑰推導（PBKDF2-HMAC-SHA256）、AES-256-GCM 加解密（步驟 4、5）
  container.py  打包格式（表頭以 AAD 一起驗證）（步驟 6）
  stego.py      LSB 容量檢查、嵌入、讀取（步驟 7、8）
  pipeline.py   整合流程：偵測、馬賽克、加密、還原（重用 face_mosaic.py）
  report.py     報告用圖與 PSNR
"""

from .aes import aes_gcm_decrypt, aes_gcm_encrypt, derive_key
from .container import Container, build_header, pack, unpack
from .errors import (
    AuthenticationError,
    CapacityError,
    FaceCryptError,
    NoFaceError,
    NoHiddenDataError,
)
from .pipeline import (
    ProtectResult,
    RestoreResult,
    compress_face,
    decompress_face,
    decrypt,
    encrypt,
    load_image,
    mosaic_block_size,
    protect_image,
    require_png,
    restore_image,
    save_png,
)
from .report import cipher_analysis_image, comparison_image, face_psnr, psnr
from .stego import choose_lsb_bits, embed_lsb, extract_lsb, lsb_capacity

__all__ = [name for name in dir() if not name.startswith("_")]
