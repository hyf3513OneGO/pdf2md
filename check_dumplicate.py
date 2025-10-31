"""
检查 source 目录下的 PDF 文件名与 target 目录下的子文件夹名的相似性，
并将匹配的 PDF 剪切到 processed 目录。

函数：detect_and_move_similar_pdfs(source_dir, target_dir, processed_dir, threshold=0.8, dry_run=False)

作者：自动生成
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import difflib
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _normalize_name(name: str) -> str:
	"""把文件/文件夹名归一化：小写，非字母数字替换为空格，多空格折叠并去除首尾。"""
	if not isinstance(name, str):
		return ""
	# 替换非字母数字为空格
	s = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", " ", name)
	s = s.lower().strip()
	s = re.sub(r"\s+", " ", s)
	return s


def detect_and_move_similar_pdfs(
	source_dir: str | Path,
	target_dir: str | Path,
	processed_dir: str | Path,
	threshold: float = 0.8,
	dry_run: bool = False,
) -> Dict[str, List[Tuple[str, str, float]]]:
	"""
	检测 `target_dir` 中的文件夹名哪些与 `source_dir` 中的 PDF 名称相似，
	并把相似的 PDF 剪切（move）到 `processed_dir`。

	参数：
	  - source_dir: 包含 PDF 的目录（只检测扩展名为 .pdf 的文件）
	  - target_dir: 包含若干子文件夹的目录，用于名字比对
	  - processed_dir: 将被剪切到的目录（若不存在会创建）
	  - threshold: 相似度阈值（0-1），默认 0.8
	  - dry_run: 如果为 True，仅报告而不实际移动文件

	返回：字典，包含三个键：
	  - moved: list of (src_path, dest_path, best_target_folder, similarity)
	  - unmatched: list of src_path
	  - ambiguous: list of (src_path, [(candidate_folder, similarity), ...]) 当存在多于一个接近相同而无法判定的候选时记录
	"""

	src = Path(source_dir)
	tgt = Path(target_dir)
	proc = Path(processed_dir)

	if not src.exists() or not src.is_dir():
		raise ValueError(f"source_dir not found or not a directory: {src}")
	if not tgt.exists() or not tgt.is_dir():
		raise ValueError(f"target_dir not found or not a directory: {tgt}")

	proc.mkdir(parents=True, exist_ok=True)

	# 列出 source 中的 pdf
	pdf_files = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
	# 列出 target 中的子文件夹名
	target_folders = [p.name for p in tgt.iterdir() if p.is_dir()]

	normalized_targets = {name: _normalize_name(name) for name in target_folders}

	moved = []
	unmatched = []
	ambiguous = []

	for pdf in pdf_files:
		stem = pdf.stem
		norm_stem = _normalize_name(stem)

		if not norm_stem:
			unmatched.append(str(pdf))
			continue

		# 计算相似度
		scores = []
		for folder_name, norm_folder in normalized_targets.items():
			ratio = difflib.SequenceMatcher(None, norm_stem, norm_folder).ratio()
			scores.append((folder_name, ratio))

		# 按相似度降序
		scores.sort(key=lambda x: x[1], reverse=True)

		best_name, best_score = scores[0]

		# 判断是否有模糊/多个候选非常接近
		close_candidates = [s for s in scores if s[1] >= max(threshold, best_score - 0.03)]

		if best_score >= threshold and len(close_candidates) == 1:
			# 确认匹配，移动文件
			dest = proc / pdf.name
			# 若目标已存在则尝试改名
			if dest.exists():
				base = dest.stem
				ext = dest.suffix
				i = 1
				while True:
					dest = proc / f"{base}_{i}{ext}"
					if not dest.exists():
						break
					i += 1

			if dry_run:
				logger.info(f"[dry-run] move {pdf} -> {dest} (matched folder '{best_name}', score={best_score:.3f})")
			else:
				shutil.move(str(pdf), str(dest))
				logger.info(f"move {pdf} -> {dest} (matched folder '{best_name}', score={best_score:.3f})")

			moved.append((str(pdf), str(dest), best_name, float(best_score)))
		else:
			# ambiguous or not matched
			if best_score >= threshold and len(close_candidates) > 1:
				ambiguous.append((str(pdf), [(c[0], float(c[1])) for c in close_candidates]))
				logger.info(f"ambiguous match for {pdf}: {close_candidates}")
			else:
				unmatched.append(str(pdf))

	return {"moved": moved, "unmatched": unmatched, "ambiguous": ambiguous}


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Detect similar pdf names and move matched files to processed dir.")
	parser.add_argument("--source", required=True, help="Source directory that contains PDF files")
	parser.add_argument("--target", required=True, help="Target directory containing folders to compare names with")
	parser.add_argument("--processed", required=True, help="Directory to move matched PDFs into")
	parser.add_argument("--threshold", type=float, default=1.0, help="Similarity threshold (0-1), default 0.8")
	parser.add_argument("--dry-run", action="store_true", help="Only report actions without moving files")

	args = parser.parse_args()

	report = detect_and_move_similar_pdfs(args.source, args.target, args.processed, threshold=args.threshold, dry_run=args.dry_run)

	logger.info("Summary:")
	logger.info(f"moved: {len(report['moved'])}")
	logger.info(f"unmatched: {len(report['unmatched'])}")
	logger.info(f"ambiguous: {len(report['ambiguous'])}")

