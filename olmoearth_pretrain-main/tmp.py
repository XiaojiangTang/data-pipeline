#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path


def unique_path(path: Path) -> Path:
    """若目标文件已存在，则自动追加序号避免覆盖。"""
    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    parent = path.parent

    idx = 1
    while True:
        candidate = parent / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def rename_illegal_chars(root: Path, dry_run: bool = False, include_dirs: bool = False):
    renamed = 0
    skipped = 0

    # 深层路径优先，避免父目录先改名影响子路径
    all_paths = sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True)

    for p in all_paths:
        if not p.exists():
            continue

        if p.is_dir() and not include_dirs:
            continue

        old_name = p.name
        new_name = old_name.replace(":", "_")

        if new_name == old_name:
            skipped += 1
            continue

        target = p.with_name(new_name)
        if target.exists():
            target = unique_path(target)

        print(f"{p}  ->  {target}")

        if not dry_run:
            p.rename(target)

        renamed += 1

    print(f"\n完成：rename={renamed}, skipped={skipped}, dry_run={dry_run}")


def main():
    parser = argparse.ArgumentParser(
        description="递归重命名文件/目录名中的非法字符，默认把 ':' 替换为 '_'"
    )
    parser.add_argument("root", type=str, help="要处理的根目录")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只预览，不真正执行改名"
    )
    parser.add_argument(
        "--include-dirs",
        action="store_true",
        help="连目录名也一起改；默认只改文件名"
    )

    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"路径不存在: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"不是目录: {root}")

    rename_illegal_chars(root, dry_run=args.dry_run, include_dirs=args.include_dirs)


if __name__ == "__main__":
    main()