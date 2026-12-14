from __future__ import annotations

import argparse
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="隔空批注：手势互动白板")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="摄像头设备编号，默认 0",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.camera < 0:
        print("摄像头编号不能小于 0。", file=sys.stderr)
        return 2
    try:
        from airboard.runtime import prepare_runtime_environment

        prepare_runtime_environment()
    except Exception as error:
        print("无法准备 MediaPipe 运行目录，请检查缓存目录写入权限。", file=sys.stderr)
        print(f"详细信息：{error}", file=sys.stderr)
        return 2
    try:
        from airboard.ui import run_app
    except ImportError as error:
        print("缺少运行依赖，请先安装 requirements.txt 中的库。", file=sys.stderr)
        print(f"详细信息：{error}", file=sys.stderr)
        return 2
    run_app(camera_index=args.camera)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
