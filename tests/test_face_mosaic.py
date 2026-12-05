"""face_mosaic 核心函式的單元測試。執行：python -m pytest -q"""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_mosaic import (  # noqa: E402
    ImageLoadError,
    UnsupportedFormatError,
    apply_mosaic,
    detect_faces,
    encode_image,
    expand_bbox,
    load_image_from_bytes,
    process_image,
)


def random_image(h=120, w=160, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_outside_region_unchanged():
    img = random_image()
    bbox = (30, 20, 50, 40)
    out = apply_mosaic(img, bbox, 10)
    mask = np.ones(img.shape[:2], bool)
    mask[20:60, 30:80] = False
    assert np.array_equal(out[mask], img[mask])
    assert not np.array_equal(out[20:60, 30:80], img[20:60, 30:80])


def test_original_not_modified():
    img = random_image()
    copy = img.copy()
    apply_mosaic(img, (0, 0, 50, 50), 8)
    assert np.array_equal(img, copy)


def test_block_is_average_color_and_channel_order_kept():
    # 單一 Block：左半純紅、右半純藍（BGR），平均應為 (B=127.5, G=0, R=127.5)
    img = np.zeros((10, 10, 3), np.uint8)
    img[:, :5] = (0, 0, 255)   # 紅 (BGR)
    img[:, 5:] = (255, 0, 0)   # 藍 (BGR)
    out = apply_mosaic(img, (0, 0, 10, 10), 10)
    assert np.all(out == out[0, 0])
    b, g, r = out[0, 0]
    assert g == 0 and abs(int(b) - 128) <= 1 and abs(int(r) - 128) <= 1

    # 純色區域馬賽克後顏色不變（驗證沒有把 B 與 R 對調）
    solid = np.zeros((20, 20, 3), np.uint8)
    solid[:] = (10, 100, 200)
    assert np.array_equal(apply_mosaic(solid, (0, 0, 20, 20), 7), solid)


def test_each_block_uniform_with_partial_edges():
    img = random_image(50, 50)
    out = apply_mosaic(img, (0, 0, 23, 23), 10)  # 23 不是 10 的倍數 -> 邊緣 Block 3px
    for y0, y1 in ((0, 10), (10, 20), (20, 23)):
        for x0, x1 in ((0, 10), (10, 20), (20, 23)):
            blk = out[y0:y1, x0:x1].reshape(-1, 3)
            assert (blk == blk[0]).all()
            expected = np.round(img[y0:y1, x0:x1].reshape(-1, 3).mean(0))
            assert np.allclose(blk[0], expected, atol=1)


def test_bbox_clipped_to_image():
    img = random_image(40, 40)
    out = apply_mosaic(img, (30, 30, 100, 100), 5)
    assert out.shape == img.shape
    assert np.array_equal(out[:30], img[:30])
    # 完全在圖片外 -> 不變
    assert np.array_equal(apply_mosaic(img, (500, 500, 10, 10), 5), img)


def test_expand_bbox():
    assert expand_bbox((10, 10, 20, 20), 0.5, (100, 100, 3)) == (0, 0, 40, 40)


def test_process_multiple_faces_given():
    img = random_image(100, 200)
    faces = [(10, 10, 30, 30), (120, 40, 40, 40)]
    res = process_image(img, 10, faces=faces)
    assert res.face_count == 2
    for x, y, w, h in faces:
        assert not np.array_equal(res.image[y:y + h, x:x + w], img[y:y + h, x:x + w])
    assert np.array_equal(res.image[80:, 60:110], img[80:, 60:110])


def test_no_face_returns_unchanged():
    img = np.full((200, 200, 3), 128, np.uint8)
    assert detect_faces(img) == []
    res = process_image(img, 10)
    assert res.face_count == 0 and np.array_equal(res.image, img)


def test_load_errors():
    with pytest.raises(UnsupportedFormatError):
        load_image_from_bytes(b"abc", "file.gif")
    with pytest.raises(ImageLoadError):
        load_image_from_bytes(b"not an image", "file.jpg")
    with pytest.raises(ImageLoadError):
        load_image_from_bytes(b"", "file.png")


def test_encode_roundtrip_png():
    img = random_image()
    data = encode_image(img, "PNG")
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(decoded, img)
    assert encode_image(img, "JPG")[:2] == b"\xff\xd8"


# ---------------------------- 隱私保護（防還原 / 防辨識）---------------------------- #

from face_mosaic import apply_solid_fill, secure_block_size  # noqa: E402


def test_secure_block_size_scales_with_face():
    assert secure_block_size((0, 0, 400, 400), 15, 6) == 67   # 大臉 -> 放大 Block
    assert secure_block_size((0, 0, 40, 40), 15, 6) == 15     # 小臉 -> 維持使用者設定


def test_secure_mode_limits_block_count():
    img = random_image(300, 300)
    res = process_image(img, 5, faces=[(0, 0, 240, 240)], mode="secure", max_blocks=6,
                        rng=np.random.default_rng(1))
    roi = res.image[:240, :240].reshape(-1, 3)
    # 6x6 格，加上隨機位移最多 7x7 = 49 種顏色
    assert len(np.unique(roi, axis=0)) <= 49
    assert res.block_sizes == [40]


def test_noise_and_offset_keep_blocks_uniform_and_outside_unchanged():
    img = random_image(100, 100)
    rng = np.random.default_rng(3)
    out = apply_mosaic(img, (10, 10, 60, 60), 20, noise=15, random_offset=True, rng=rng)
    mask = np.ones(img.shape[:2], bool)
    mask[10:70, 10:70] = False
    assert np.array_equal(out[mask], img[mask])
    assert len(np.unique(out[10:70, 10:70].reshape(-1, 3), axis=0)) <= 16  # 最多 4x4 格


def test_secure_output_is_not_reproducible():
    img = random_image(100, 100)
    a = process_image(img, 10, faces=[(0, 0, 80, 80)], mode="secure").image
    b = process_image(img, 10, faces=[(0, 0, 80, 80)], mode="secure").image
    assert not np.array_equal(a, b)


def test_solid_fill_removes_all_information():
    img = random_image(100, 100)
    out = apply_solid_fill(img, (20, 20, 30, 30))
    assert (out[20:50, 20:50] == 0).all()
    assert np.array_equal(out[60:], img[60:])
    res = process_image(img, 10, faces=[(20, 20, 30, 30)], mode="solid")
    assert res.block_sizes == [0] and (res.image[20:50, 20:50] == 0).all()


def test_invalid_mode():
    with pytest.raises(ValueError):
        process_image(random_image(), 10, faces=[], mode="blur")


# ---------------------------- QR Code / 條碼 / 手動區域 ---------------------------- #

from face_mosaic import KIND_CODE, KIND_FACE, KIND_MANUAL, detect_codes  # noqa: E402

_L = ["0001101", "0011001", "0010011", "0111101", "0100011",
      "0110001", "0101111", "0111011", "0110111", "0001011"]
_G = ["0100111", "0110011", "0011011", "0100001", "0011101",
      "0111001", "0000101", "0010001", "0001001", "0010111"]
_R = ["1110010", "1100110", "1101100", "1000010", "1011100",
      "1001110", "1010000", "1000100", "1001000", "1110100"]
_PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
           "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def make_ean13(digits12="471234567890", module=3, height=120):
    """產生 EAN-13 條碼圖片（BGR，白底黑條），用來測試條碼偵測。"""
    d = [int(c) for c in digits12]
    check = (10 - (sum(d[0::2]) + 3 * sum(d[1::2])) % 10) % 10
    d.append(check)
    bits = "101"
    for i, ch in enumerate(d[1:7]):
        bits += (_L if _PARITY[d[0]][i] == "L" else _G)[ch]
    bits += "01010" + "".join(_R[c] for c in d[7:]) + "101"
    row = np.array([0 if b == "1" else 255 for b in bits], np.uint8)
    img = np.repeat(np.repeat(row[None, :], height, 0), module, 1)
    img = cv2.copyMakeBorder(img, 20, 20, 30, 30, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def make_qr(text="A123456789 0912-345-678", size=200):
    qr = cv2.QRCodeEncoder.create().encode(text)
    qr = cv2.resize(qr, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)


def scene_with_codes():
    canvas = np.full((440, 960, 3), 230, np.uint8)
    canvas[40:240, 40:240] = make_qr()
    canvas[40:240, 300:500] = make_qr("https://example.com/ticket/9876")
    bc = make_ean13()
    canvas[260:260 + bc.shape[0], 560:560 + bc.shape[1]] = bc
    return cv2.GaussianBlur(canvas, (3, 3), 0)  # 模擬相機拍攝的輕微模糊


def _attack_variants(img):
    """模擬攻擊者嘗試多種前處理（原圖、模糊、縮放）來解碼。"""
    yield img
    yield cv2.GaussianBlur(img, (3, 3), 0)
    yield cv2.GaussianBlur(img, (7, 7), 0)
    for scale in (0.5, 0.25):
        yield cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def qr_decodable(img):
    for v in _attack_variants(img):
        ok, texts, _, _ = cv2.QRCodeDetector().detectAndDecodeMulti(v)
        if ok and any(t for t in texts):
            return True
    return False


def barcode_decodable(img):
    for v in _attack_variants(img):
        ret = cv2.barcode.BarcodeDetector().detectAndDecodeMulti(v)
        ok, infos = ret[0], ret[1]
        if ok and any(i for i in infos):
            return True
    return False


def test_detect_codes_finds_qr_and_barcode():
    img = scene_with_codes()
    assert qr_decodable(img) and barcode_decodable(img)  # 前提：原圖可被掃描
    boxes = detect_codes(img)
    assert len(boxes) == 3
    assert detect_codes(np.full((200, 200, 3), 128, np.uint8)) == []


@pytest.mark.parametrize("mode", ["mosaic", "secure", "solid"])
def test_codes_unreadable_after_processing(mode):
    img = scene_with_codes()
    res = process_image(img, 2, faces=[], detect_codes_enabled=True, mode=mode)
    assert len(res.codes) == 3
    assert not qr_decodable(res.image)
    assert not barcode_decodable(res.image)


def test_manual_regions_and_kinds():
    img = random_image(200, 200)
    res = process_image(img, 10, faces=[(0, 0, 40, 40)],
                        manual_regions=[(100, 100, 50, 50), (500, 500, 10, 10), (190, 190, 30, 30)])
    kinds = [r.kind for r in res.regions]
    assert kinds == [KIND_FACE, KIND_MANUAL, KIND_MANUAL]   # 完全在圖片外的區域被忽略
    assert res.manual == [(100, 100, 50, 50), (190, 190, 30, 30)]
    assert not np.array_equal(res.image[100:150, 100:150], img[100:150, 100:150])
    assert np.array_equal(res.image[50:90, 50:90], img[50:90, 50:90])
    assert res.face_count == 1 and res.codes == []
