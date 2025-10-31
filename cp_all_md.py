#!/usr/bin/env python3

from __future__ import annotations

import os
import shutil
import json
import argparse
from typing import Dict, List, Tuple


def _is_md(filename: str) -> bool:
    return filename.lower().endswith(".md")



def copy_md_from_vlm_subdirs(root_dir: str, dest_dir: str, recursive: bool = True,
                            flatten: bool = True, overwrite: bool = False) -> List[Tuple[str, str, str]]:
    """复制每个子目录下 vlm 目录中的 .md 文件到目标目录。

    Args:
        root_dir: 顶层目录，遍历其直接子目录。
        dest_dir: 目标目录，必要时创建。
        recursive: 在 vlm 目录中是否递归查找（默认 True）。
        flatten: 是否将所有文件扁平化放入 dest_dir（默认 True，不创建子目录，目标目录只包含 md 文件）。
        overwrite: 是否覆盖已存在的目标文件（默认 False）。

    Returns:
        已复制文件的列表，元素为 (src_abs_path, dest_abs_path, source_subdir)
    """

    if not os.path.isdir(root_dir):
        raise ValueError(f"指定的根目录不存在或不是目录: {root_dir}")

    os.makedirs(dest_dir, exist_ok=True)
    copied: List[Tuple[str, str, str]] = []

    for name in sorted(os.listdir(root_dir)):
        subpath = os.path.join(root_dir, name)
        if not os.path.isdir(subpath):
            continue

        vlm_dir = os.path.join(subpath, "vlm")
        if not os.path.isdir(vlm_dir):
            continue

        if recursive:
            walker = os.walk(vlm_dir)
        else:
            # 非递归：只列出顶层文件
            def _walk_once(p):
                yield p, [], [f for f in os.listdir(p) if os.path.isfile(os.path.join(p, f))]

            walker = _walk_once(vlm_dir)

        for dirpath, _, filenames in walker:
            rel_base = os.path.relpath(dirpath, vlm_dir)
            for fn in filenames:
                if not _is_md(fn):
                    continue
                src = os.path.join(dirpath, fn)

                if flatten:
                    # 直接使用原始文件名
                    dest_path = os.path.join(dest_dir, fn)
                else:
                    # 保留子目录结构： dest/<subdir>/<relpath>
                    rel = os.path.normpath(os.path.join(rel_base, fn)) if rel_base != os.curdir else fn
                    dest_subdir = os.path.join(dest_dir, name, os.path.dirname(rel)) if os.path.dirname(rel) else os.path.join(dest_dir, name)
                    os.makedirs(dest_subdir, exist_ok=True)
                    dest_path = os.path.join(dest_subdir, os.path.basename(rel))

                if os.path.exists(dest_path) and not overwrite:
                    # 跳过已存在的文件
                    continue

                shutil.copy2(src, dest_path)
                # 记录源、目标和来源的顶级子目录名，便于统计
                copied.append((src, dest_path, name))

    return copied


def main():
    parser = argparse.ArgumentParser(description="将每个子目录下 vlm 中的 .md 文件复制到目标目录")
    parser.add_argument("--root", default=".", help="要检查的根目录（默认当前目录）")
    parser.add_argument("--dest", required=True, help="目标目录，必须提供")
    parser.add_argument("--no-recursive", dest="recursive", action="store_false",
                        help="仅检查 vlm 顶层文件，不递归")
    # 默认扁平化；提供 --no-flatten 用于保留子目录结构
    parser.add_argument("--no-flatten", dest="flatten", action="store_false",
                        help="保留子目录结构（在目标目录中为每个子目录创建对应目录）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖目标目录中已存在的同名文件")

    args = parser.parse_args()

    try:
        copied = copy_md_from_vlm_subdirs(args.root, args.dest, recursive=args.recursive,
                                         flatten=args.flatten, overwrite=args.overwrite)
    except ValueError as e:
        parser.error(str(e))

    # 打印简要汇总
    summary: Dict[str, int] = {}
    for _, _, subdir in copied:
        summary[subdir] = summary.get(subdir, 0) + 1

    print(json.dumps({
        "total_copied": len(copied),
        "by_subdir": summary
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
