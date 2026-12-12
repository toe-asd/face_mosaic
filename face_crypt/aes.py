"""
aes.py — 金鑰推導與 AES-256-GCM 加解密（對應加密步驟 4、5；解密步驟 3）。

- 金鑰推導：PBKDF2-HMAC-SHA256，200,000 次迭代，16 bytes 隨機 salt → 32 bytes（256-bit）AES 金鑰。
- 加密：AES-256-GCM，12 bytes 隨機 nonce。GCM 會在密文後面附上 16 bytes 驗證標籤，
  同時保證機密性與完整性（密碼錯誤或資料被改過，解密就會失敗），所以不需要另外做 HMAC。
- 表頭（人臉座標、salt、nonce 等）以 AAD（附加驗證資料）一起驗證：不加密，但改了就驗證失敗。
"""

import hashlib

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .errors import AuthenticationError, FaceCryptError

SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
KEY_LEN = 32                  # 256-bit
PBKDF2_ITER = 200_000


def derive_key(password: str, salt: bytes) -> bytes:
    """【加密步驟 4／解密步驟 3】用 PBKDF2-HMAC-SHA256（200,000 次）從密碼推導 32 bytes 的 AES-256 金鑰。"""
    if not password:
        raise FaceCryptError("密碼不可為空白。")
    if len(salt) != SALT_LEN:
        raise FaceCryptError(f"salt 長度必須是 {SALT_LEN} bytes。")
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITER, dklen=KEY_LEN)


def aes_gcm_encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes:
    """【加密步驟 5】AES-256-GCM 加密，回傳「密文 + 16 bytes 驗證標籤」。
    同一把金鑰絕對不能重複使用同一個 nonce；本工具每次加密都產生新的 salt 與 nonce。"""
    if len(key) != KEY_LEN:
        raise FaceCryptError("AES-256 金鑰長度必須是 32 bytes。")
    if len(nonce) != NONCE_LEN:
        raise FaceCryptError(f"nonce 長度必須是 {NONCE_LEN} bytes。")
    return AESGCM(key).encrypt(nonce, plaintext, aad)


def aes_gcm_decrypt(key: bytes, nonce: bytes, data: bytes, aad: bytes) -> bytes:
    """【解密步驟 3】驗證標籤並解密；驗證失敗（密碼錯誤或資料被修改）就丟出 AuthenticationError，不回傳任何明文。"""
    if len(key) != KEY_LEN or len(nonce) != NONCE_LEN:
        raise FaceCryptError("金鑰或 nonce 長度不正確。")
    try:
        return AESGCM(key).decrypt(nonce, data, aad)
    except InvalidTag:
        raise AuthenticationError(
            "驗證失敗：密碼錯誤或圖片已被修改（AES-GCM 驗證標籤不符），未輸出任何圖片。"
        ) from None
