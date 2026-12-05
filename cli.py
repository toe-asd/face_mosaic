"""
cli.py — 命令列版本（不需開啟瀏覽器即可批次處理）。

範例：
    python cli.py input.jpg
    python cli.py input.jpg -o output.png --block-size 20 --padding 0.1
    python cli.py input.jpg --region 100,200,300,80 --region 50,50,40,40   # 手動遮蔽區域
"""

import argparse
import os
import sys

from face_mosaic import KIND_LABELS, FaceMosaicError, load_image, process_image, save_image


def parse_region(text: str):
    """把 'x,y,w,h' 轉成 tuple，供 argparse 使用。"""
    try:
        x, y, w, h = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"區域格式錯誤：{text}（應為 x,y,寬度,高度，例如 100,200,300,80）")
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"區域的寬度與高度必須大於 0：{text}")
    return x, y, w, h


def main() -> int:
    # Windows 中文主控台 (cp950) 無法顯示部分符號，避免輸出時發生 UnicodeEncodeError
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Automatic Face Mosaic Generator")
    parser.add_argument("input", help="輸入圖片路徑（JPG / JPEG / PNG）")
    parser.add_argument("-o", "--output", help="輸出路徑（.jpg 或 .png），預設為 <輸入檔名>_mosaic.<副檔名>")
    parser.add_argument("-b", "--block-size", type=int, default=15, help="馬賽克方塊大小（預設 15）")
    parser.add_argument("-p", "--padding", type=float, default=0.1, help="人臉框擴大比例（預設 0.1）")
    parser.add_argument("-n", "--min-neighbors", type=int, default=5, help="偵測嚴格度（預設 5）")
    parser.add_argument("--no-profile", action="store_true", help="不偵測側臉")
    parser.add_argument("-m", "--mode", choices=["secure", "mosaic", "solid"], default="secure",
                        help="secure=加強馬賽克（預設）、mosaic=標準馬賽克、solid=純色遮蔽")
    parser.add_argument("--max-blocks", type=int, default=6,
                        help="secure 模式：臉的長邊最多切成幾格（預設 6）")
    parser.add_argument("--noise", type=float, default=12.0,
                        help="secure 模式：每個 Block 的隨機雜訊強度（預設 12）")
    parser.add_argument("--no-codes", action="store_true", help="不偵測 QR Code／條碼")
    parser.add_argument("-r", "--region", type=parse_region, action="append", default=[],
                        metavar="X,Y,W,H", help="手動遮蔽區域，可重複指定多次")
    args = parser.parse_args()

    if args.block_size < 1:
        parser.error("--block-size 必須 >= 1")

    output = args.output
    if output is None:
        stem, ext = os.path.splitext(args.input)
        output = f"{stem}_mosaic{ext}"

    try:
        image = load_image(args.input)
        result = process_image(
            image, args.block_size, padding=args.padding,
            min_neighbors=args.min_neighbors, detect_profile=not args.no_profile,
            mode=args.mode, max_blocks=args.max_blocks, noise=args.noise,
            detect_codes_enabled=not args.no_codes, manual_regions=args.region,
        )
        if result.face_count == 0:
            print("⚠️  沒有偵測到任何人臉。")
        if not result.regions:
            print("⚠️  沒有任何需要遮蔽的區域，未輸出檔案。")
            return 2
        counters = {}
        for r in result.regions:
            counters[r.kind] = counters.get(r.kind, 0) + 1
            x, y, w, h = r.bbox
            size = f"block={r.block_size}" if r.block_size else "純色遮蔽"
            print(f"  {KIND_LABELS[r.kind]} #{counters[r.kind]}: "
                  f"x={x}, y={y}, width={w}, height={h}, {size}")
        save_image(result.image, output)
    except FaceMosaicError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    summary = "、".join(f"{KIND_LABELS[k]} {n} 處" for k, n in counters.items())
    print(f"✅ 已遮蔽：{summary}，結果已儲存至：{output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
