"""
crypt_cli.py — 人臉加密／還原的命令列介面（核心邏輯都在 face_crypt/ 套件）。

範例：
    python crypt_cli.py encrypt -i photo.jpg -o protected.png -p 密碼
    python crypt_cli.py decrypt -i protected.png -o restored.png -p 密碼 --original photo.jpg
    可選參數：--lossless（臉部改用 PNG 無損壓縮）、--block-size（馬賽克區塊大小）、
              --no-profile（不偵測側臉）、--no-report（不輸出報告圖）

省略 -p 時會用不顯示的方式詢問密碼，避免密碼留在指令紀錄裡。
加密演算法：AES-256-GCM（金鑰由 PBKDF2-HMAC-SHA256 從密碼推導）。
"""

import argparse
import getpass
import os
import sys

import face_mosaic as fm
from face_crypt import (
    FaceCryptError,
    cipher_analysis_image,
    comparison_image,
    decrypt,
    encrypt,
    face_psnr,
    load_image,
)


def run_encrypt(args) -> None:
    """encrypt 子指令：加密並輸出 PNG，另外在同一個資料夾輸出 comparison.png 與 cipher_analysis.png。"""
    password = args.password or getpass.getpass("請輸入密碼：")
    original = load_image(args.input)
    result = encrypt(args.input, args.output, password, lossless=args.lossless,
                     block_size=args.block_size, detect_profile=not args.no_profile)
    print(f"偵測到 {len(result.faces)} 張人臉：{result.faces}")
    print(f"藏入資料 {result.payload_size:,} bytes，每通道使用 {result.lsb_bits} 個 LSB"
          f"（可用 {result.capacity:,} bytes）")
    print(f"已輸出：{args.output}")

    if not args.no_report:
        folder = os.path.dirname(os.path.abspath(args.output))
        comp = os.path.join(folder, "comparison.png")
        cipher = os.path.join(folder, "cipher_analysis.png")
        fm.save_image(comparison_image(original, result.mosaic_only, result.image), comp)
        fm.save_image(cipher_analysis_image(result.plaintext, result.ciphertext, password,
                                            result.salt, result.nonce), cipher)
        print(f"報告用圖：{comp}、{cipher}")


def run_decrypt(args) -> None:
    """decrypt 子指令：驗證密碼後還原；有 --original 時印出每張臉的 PSNR。"""
    password = args.password or getpass.getpass("請輸入密碼：")
    result = decrypt(args.input, args.output, password)
    print(f"驗證成功，已還原 {len(result.faces)} 張人臉：{args.output}")
    if args.original:
        original = load_image(args.original)
        if original.shape != result.image.shape:
            raise FaceCryptError("--original 的圖片尺寸與還原圖不同，無法計算 PSNR。")
        for i, v in enumerate(face_psnr(original, result.image, result.faces), 1):
            print(f"  臉 {i} PSNR：{'∞（像素完全相同）' if v == float('inf') else f'{v:.2f} dB'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="人臉馬賽克加密與還原（AES-256-GCM + LSB 隱寫）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("encrypt", help="偵測人臉、打馬賽克，並把加密的原臉藏進圖片")
    pe.add_argument("-i", "--input", required=True, help="輸入圖片（JPG / PNG）")
    pe.add_argument("-o", "--output", required=True, help="輸出圖片（必須是 .png）")
    pe.add_argument("-p", "--password", help="密碼（省略則互動輸入）")
    pe.add_argument("--lossless", action="store_true", help="臉部改用 PNG 無損壓縮（藏入資料較大）")
    pe.add_argument("--block-size", type=int, default=None, help="馬賽克區塊大小（預設 max(16, 臉寬 // 10)）")
    pe.add_argument("--no-profile", action="store_true", help="不偵測側臉")
    pe.add_argument("--no-report", action="store_true", help="不輸出 comparison.png 與 cipher_analysis.png")
    pe.set_defaults(func=run_encrypt)

    pd = sub.add_parser("decrypt", help="驗證密碼並還原清晰的人臉")
    pd.add_argument("-i", "--input", required=True, help="加密後的 PNG")
    pd.add_argument("-o", "--output", required=True, help="還原後的輸出圖片（.png）")
    pd.add_argument("-p", "--password", help="密碼（省略則互動輸入）")
    pd.add_argument("--original", help="原圖路徑（選填，用來計算臉部 PSNR）")
    pd.set_defaults(func=run_decrypt)
    return parser


def main(argv=None) -> int:
    # Windows 中文主控台 (cp950) 無法顯示部分符號，避免輸出時發生 UnicodeEncodeError
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    args = build_parser().parse_args(argv)
    try:
        args.func(args)
        return 0
    except (FaceCryptError, fm.FaceMosaicError) as e:
        print(f"錯誤：{e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
