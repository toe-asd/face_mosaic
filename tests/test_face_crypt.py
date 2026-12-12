"""face_crypt 套件的單元測試。執行：python -m pytest -q

大部分測試用隨機圖片＋手動指定的人臉框（faces=...），不需要準備照片。
若設定環境變數 FACE_CRYPT_TEST_IMAGE 指向一張含正臉的照片，會多跑一項真實偵測的測試。
"""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_crypt import (  # noqa: E402
    AuthenticationError,
    CapacityError,
    FaceCryptError,
    NoFaceError,
    NoHiddenDataError,
    aes_gcm_decrypt,
    aes_gcm_encrypt,
    build_header,
    choose_lsb_bits,
    decrypt,
    derive_key,
    embed_lsb,
    encrypt,
    extract_lsb,
    lsb_capacity,
    mosaic_block_size,
    pack,
    protect_image,
    restore_image,
    unpack,
)

PASSWORD = "correct horse 正確密碼"
FACES = [(40, 30, 80, 90), (200, 60, 64, 64)]


def photo(h=240, w=320, seed=0):
    """平滑的隨機彩色圖：比純雜訊好壓縮，接近真實照片。"""
    small = np.random.default_rng(seed).integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def face_roi(img, box):
    x, y, w, h = box
    return img[y:y + h, x:x + w]


# --- 規格要求的四項測試 ---------------------------------------------------

def test_1_correct_password_restores_lossless_exactly():
    img = photo()
    res = protect_image(img, PASSWORD, lossless=True, faces=FACES)
    for box in FACES:
        assert not np.array_equal(face_roi(res.image, box), face_roi(img, box))   # 看得到的是馬賽克
    restored = restore_image(res.image, PASSWORD).image
    for box in FACES:
        assert np.array_equal(face_roi(restored, box), face_roi(img, box))        # 像素完全相同


def test_2_wrong_password_fails_authentication(tmp_path):
    src, enc, out = tmp_path / "in.png", tmp_path / "enc.png", tmp_path / "out.png"
    cv2.imwrite(str(src), photo())
    res = protect_image(photo(), PASSWORD, faces=FACES)
    cv2.imwrite(str(enc), res.image)
    with pytest.raises(AuthenticationError, match="驗證失敗"):
        decrypt(str(enc), str(out), PASSWORD + "x")
    assert not out.exists()                                                       # 不輸出任何圖片


def test_3_one_char_password_change_flips_about_255_of_256_bytes():
    salt, nonce = os.urandom(16), os.urandom(12)
    data = bytes(100_000)
    ca = aes_gcm_encrypt(derive_key(PASSWORD, salt), nonce, data, b"")
    cb = aes_gcm_encrypt(derive_key(PASSWORD[:-1] + chr(ord(PASSWORD[-1]) + 1), salt), nonce, data, b"")
    diff = np.mean(np.frombuffer(ca, np.uint8) != np.frombuffer(cb, np.uint8))
    assert abs(diff - 255 / 256) < 0.002


def test_4_jpeg_destroys_hidden_data(tmp_path):
    res = protect_image(photo(), PASSWORD, faces=FACES)
    jpg = tmp_path / "protected.jpg"
    cv2.imwrite(str(jpg), res.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with pytest.raises(FaceCryptError):
        decrypt(str(jpg), str(tmp_path / "out.png"), PASSWORD)


# --- 各模組的單元測試 -----------------------------------------------------

def test_key_is_deterministic_256_bit_and_salted():
    salt = bytes(16)
    key = derive_key(PASSWORD, salt)
    assert len(key) == 32 and key == derive_key(PASSWORD, salt)
    assert derive_key(PASSWORD, b"\x01" * 16) != key                             # salt 不同，金鑰不同
    with pytest.raises(FaceCryptError):
        derive_key("", salt)


def test_aes_gcm_roundtrip_and_authentication():
    key, nonce = derive_key(PASSWORD, bytes(16)), os.urandom(12)
    ct = aes_gcm_encrypt(key, nonce, b"secret face", b"header")
    assert len(ct) == len(b"secret face") + 16                                   # 密文 + 16 bytes 標籤
    assert aes_gcm_decrypt(key, nonce, ct, b"header") == b"secret face"
    with pytest.raises(AuthenticationError):
        aes_gcm_decrypt(derive_key("wrong", bytes(16)), nonce, ct, b"header")    # 金鑰錯誤
    with pytest.raises(AuthenticationError):
        aes_gcm_decrypt(key, nonce, ct, b"HEADER")                               # AAD 被改


def test_ciphertext_is_roughly_uniform():
    ct = aes_gcm_encrypt(derive_key(PASSWORD, bytes(16)), bytes(12), bytes(256 * 400), b"")
    counts = np.bincount(np.frombuffer(ct[:-16], np.uint8), minlength=256)
    assert counts.min() > 250 and counts.max() < 560          # 期望值 400，容許合理波動


def test_pack_unpack_and_tamper_detection():
    salt, nonce = os.urandom(16), os.urandom(12)
    key = derive_key(PASSWORD, salt)
    header = build_header(FACES, [3, 2], salt, nonce)
    blob = pack(header, aes_gcm_encrypt(key, nonce, b"abcde", header))
    box = unpack(blob)
    assert box.faces == FACES and box.lengths == [3, 2] and box.nonce == nonce
    assert aes_gcm_decrypt(key, box.nonce, box.ciphertext, box.header) == b"abcde"

    for index in (-1, 7):                                     # 改密文最後一個 byte／改表頭的人臉座標
        tampered = bytearray(blob)
        tampered[index] ^= 1
        box = unpack(bytes(tampered))
        with pytest.raises(AuthenticationError):
            aes_gcm_decrypt(key, box.nonce, box.ciphertext, box.header)
    with pytest.raises(NoHiddenDataError):
        unpack(b"XXXX" + blob[4:])
    with pytest.raises(FaceCryptError, match="舊版"):
        unpack(blob[:4] + b"\x02" + blob[5:])                 # 舊的混沌加密格式


@pytest.mark.parametrize("bits", [1, 2])
def test_lsb_roundtrip_and_small_change(bits):
    img = photo()
    data = os.urandom(lsb_capacity(img.shape, bits))
    out = embed_lsb(img, data, bits)
    assert extract_lsb(out)[:len(data)] == data
    assert np.abs(out.astype(int) - img).max() <= 3            # 每個通道最多只改最低 2 位元


def test_lsb_order_starts_at_first_pixel_green():
    img = np.zeros((2, 2, 3), np.uint8)
    out = embed_lsb(img, b"\x80", 1)                           # 第一個位元是 1
    r, g, b = out[0, 0, 2], out[0, 0, 1], out[0, 0, 0]          # OpenCV 是 BGR
    assert r & 0b11 == 1 and g & 1 == 1 and b & 1 == 0


def test_capacity_falls_back_to_2_bits_then_errors():
    shape = (100, 120, 3)
    assert choose_lsb_bits(shape, lsb_capacity(shape, 1)) == 1
    assert choose_lsb_bits(shape, lsb_capacity(shape, 1) + 1) == 2
    with pytest.raises(CapacityError, match="需要"):
        choose_lsb_bits(shape, lsb_capacity(shape, 2) + 1)


def test_only_face_regions_change_beyond_lsb():
    img = photo()
    res = protect_image(img, PASSWORD, faces=FACES)
    mask = np.ones(img.shape[:2], bool)
    for x, y, w, h in FACES:
        mask[y:y + h, x:x + w] = False
    assert np.array_equal(res.mosaic_only[mask], img[mask])                     # 馬賽克只改臉
    assert np.abs(res.image[mask].astype(int) - img[mask]).max() <= 3           # 臉以外只有 LSB 變動


def test_block_size_rule():
    assert mosaic_block_size(100) == 16
    assert mosaic_block_size(300) == 30
    assert mosaic_block_size(300, 8) == 8


def test_no_face_and_bad_output_errors(tmp_path):
    with pytest.raises(NoFaceError):
        protect_image(np.full((200, 200, 3), 128, np.uint8), PASSWORD)
    src = tmp_path / "in.png"
    cv2.imwrite(str(src), photo())
    with pytest.raises(FaceCryptError, match="png"):
        encrypt(str(src), str(tmp_path / "out.jpg"), PASSWORD)


def test_plain_image_has_no_hidden_data():
    img = photo()
    img.reshape(-1)[2] &= 0b11111100                           # 第一個像素 R 的 LSB 設定 = 0
    with pytest.raises(NoHiddenDataError):
        restore_image(img, PASSWORD)


@pytest.mark.skipif(not os.environ.get("FACE_CRYPT_TEST_IMAGE"), reason="未設定 FACE_CRYPT_TEST_IMAGE")
def test_real_photo_end_to_end(tmp_path):
    src = os.environ["FACE_CRYPT_TEST_IMAGE"]
    enc, dec = tmp_path / "enc.png", tmp_path / "dec.png"
    res = encrypt(src, str(enc), PASSWORD, lossless=True)
    restored = decrypt(str(enc), str(dec), PASSWORD).image
    original = cv2.imread(src)
    for box in res.faces:
        assert np.array_equal(face_roi(restored, box), face_roi(original, box))
