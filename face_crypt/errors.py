"""errors.py — 人臉加密工具共用的例外類別（錯誤訊息一律為繁體中文）。"""


class FaceCryptError(Exception):
    """人臉加密／還原流程中所有可預期錯誤的基底類別。"""


class NoFaceError(FaceCryptError):
    """【加密步驟 2】沒有偵測到任何人臉。"""


class CapacityError(FaceCryptError):
    """【加密步驟 7】圖片的 LSB 容量不足以藏入資料。"""


class NoHiddenDataError(FaceCryptError):
    """【解密步驟 2】圖片裡找不到藏入的資料（magic 不符或 LSB 設定無效）。"""


class AuthenticationError(FaceCryptError):
    """【解密步驟 3】AES-GCM 驗證失敗：密碼錯誤或圖片已被修改。"""
