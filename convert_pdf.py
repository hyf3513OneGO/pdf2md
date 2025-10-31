# Copyright (c) Opendatalab. All rights reserved.
import copy
import json
import os
import time
from pathlib import Path
from tqdm import tqdm
from loguru import logger
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from mineru.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2, prepare_env, read_fn
from mineru.data.data_reader_writer import FileBasedDataWriter
from mineru.utils.draw_bbox import draw_layout_bbox, draw_span_bbox
from mineru.utils.enum_class import MakeMode
from mineru.backend.vlm.vlm_analyze import doc_analyze as vlm_doc_analyze
from mineru.backend.pipeline.pipeline_analyze import doc_analyze as pipeline_doc_analyze
from mineru.backend.pipeline.pipeline_middle_json_mkcontent import union_make as pipeline_union_make
from mineru.backend.pipeline.model_json_to_middle_json import result_to_middle_json as pipeline_result_to_middle_json
from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make
from mineru.utils.guess_suffix_or_lang import guess_suffix_by_path

# ---------------- SwanLab 可选集成 ----------------
try:
    import swanlab  # pip install swanlab
except Exception:
    swanlab = None

_SWAN_ENABLED = False  # 运行时决定
def _swan_init(project: str, config: dict):
    global _SWAN_ENABLED
    if swanlab is None:
        logger.warning("SwanLab 未安装，跳过云端记录。")
        _SWAN_ENABLED = False
        return
    try:
        swanlab.init(project=project, config=config)  # 需提前 swanlab login
        _SWAN_ENABLED = True
        logger.info(f"SwanLab 已启用，项目：{project}")
    except Exception as e:
        logger.warning(f"SwanLab 初始化失败，将仅记录本地日志：{e}")
        _SWAN_ENABLED = False

def _swan_log_metrics(file_name: str, page_count: int, seconds: float):
    if not _SWAN_ENABLED:
        return
    payload = {
        "process_time_sec": float(seconds),
        "page_count": int(page_count) if page_count is not None else -1,
    }
    # 文件名使用文本类型（若当前版本不可用则回退为字符串）
    try:
        if hasattr(swanlab, "Text"):
            payload["file_name"] = swanlab.Text(file_name)
        else:
            payload["file_name"] = file_name
    except Exception:
        payload["file_name"] = file_name
    try:
        swanlab.log(payload)
    except Exception as e:
        logger.warning(f"SwanLab 上报失败：{e}")
# -------------------------------------------------

# 简单工具：顺序分批
def _chunked(iterable, n):
    it = iter(iterable)
    while True:
        chunk = list([x for _, x in zip(range(n), it)])
        if not chunk:
            break
        yield chunk

def _extract_page_count(pdf_info, default=None, pdf_bytes: bytes | None = None):
    """
    尽量从 pdf_info 提取页数；若不可得则尝试从 pdf_bytes 推断；最后返回 default。

    增强点：
      - 支持更多常用字段名（num_pages/numPages/page_total/...）
      - 支持 pdf_info["pages"] 为 list 或 dict
      - 若 pdf_bytes 可用，优先尝试用 PyPDF2 或 pypdfium2 读取实际页数（如果相应库存在）
    """
    # 1) 基本校验
    if isinstance(pdf_info, dict):
        # 常见字段名
        candidate_keys = (
            "page_count",
            "page_total",
            "n_pages",
            "num_pages",
            "numPages",
            "numPagesTotal",
            "total_pages",
            "pages_total",
            "npage",
            "pageNum",
            "pages_count",
        )
        for k in candidate_keys:
            if k in pdf_info:
                try:
                    return int(pdf_info[k])
                except Exception:
                    # 继续尝试其他字段
                    pass

        # pages 可能是 list 或 dict（有些后端会返回 dict，key 为页码）
        if "pages" in pdf_info:
            pages_val = pdf_info["pages"]
            try:
                if isinstance(pages_val, list):
                    return len(pages_val)
                if isinstance(pages_val, dict):
                    # 有些实现会返回 {"1": {...}, "2": {...}} 或 {0: {...}}
                    return len(list(pages_val.keys()))
            except Exception:
                pass

    # 2) 若 pdf_bytes 可用则尝试解析真实页数（优先使用 PyPDF2，因为常见且轻量）
    if pdf_bytes:
        try:
            from io import BytesIO
            try:
                # PyPDF2 新版
                from PyPDF2 import PdfReader
                reader = PdfReader(BytesIO(pdf_bytes))
                try:
                    return len(reader.pages)
                except Exception:
                    # older PyPDF2 may use getNumPages
                    try:
                        return int(reader.getNumPages())
                    except Exception:
                        pass
            except Exception:
                # 尝试 pypdfium2
                try:
                    import pypdfium2 as pdfium
                    # pypdfium2 支持从 bytes 创建 PdfDocument via memory
                    doc = pdfium.PdfDocument(pdf_bytes)
                    try:
                        n = len(doc)
                        return int(n)
                    except Exception:
                        try:
                            return int(doc.page_count)
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception:
            pass

    return default

def _process_output(
        pdf_info,
        pdf_bytes,
        pdf_file_name,
        local_md_dir,
        local_image_dir,
        md_writer,
        f_draw_layout_bbox,
        f_draw_span_bbox,
        f_dump_orig_pdf,
        f_dump_md,
        f_dump_content_list,
        f_dump_middle_json,
        f_dump_model_output,
        f_make_md_mode,
        middle_json,
        model_output=None,
        is_pipeline=True
):
    if f_draw_layout_bbox:
        draw_layout_bbox(pdf_info, pdf_bytes, local_md_dir, f"{pdf_file_name}_layout.pdf")
    if f_draw_span_bbox:
        draw_span_bbox(pdf_info, pdf_bytes, local_md_dir, f"{pdf_file_name}_span.pdf")
    if f_dump_orig_pdf:
        md_writer.write(f"{pdf_file_name}_origin.pdf", pdf_bytes)

    image_dir = str(os.path.basename(local_image_dir))
    if f_dump_md:
        make_func = pipeline_union_make if is_pipeline else vlm_union_make
        md_content_str = make_func(pdf_info, f_make_md_mode, image_dir)
        md_writer.write_string(f"{pdf_file_name}.md", md_content_str)

    if f_dump_content_list:
        make_func = pipeline_union_make if is_pipeline else vlm_union_make
        content_list = make_func(pdf_info, MakeMode.CONTENT_LIST, image_dir)
        md_writer.write_string(f"{pdf_file_name}_content_list.json",
                               json.dumps(content_list, ensure_ascii=False, indent=4))

    if f_dump_middle_json:
        md_writer.write_string(f"{pdf_file_name}_middle.json",
                               json.dumps(middle_json, ensure_ascii=False, indent=4))

    if f_dump_model_output:
        md_writer.write_string(f"{pdf_file_name}_model.json",
                               json.dumps(model_output, ensure_ascii=False, indent=4))

    logger.info(f"local output dir is {local_md_dir}")

# 单文件处理（用于并发阶段）。注意：这里不再做 PDF 转换，只发起 HTTP 推理 + 写文件 + SwanLab 上报。
def _process_one_vlm_already_converted(
    idx: int,
    pdf_bytes_converted: bytes,   # 串行转换后的 bytes
    pdf_file_name: str,
    output_dir: str,
    server_url: str | None,
    f_draw_layout_bbox: bool,
    f_dump_orig_pdf: bool,
    f_dump_md: bool,
    f_dump_content_list: bool,
    f_dump_middle_json: bool,
    f_dump_model_output: bool,
    f_make_md_mode: MakeMode,
    backend: str,                 # 去掉 "vlm-" 前缀后的后端名
):
    parse_method = "vlm"
    t0 = time.perf_counter()

    # 各自目录，避免并发写冲突
    local_image_dir, local_md_dir = prepare_env(output_dir, pdf_file_name, parse_method)
    image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(local_md_dir)

    # 发起 VLM 推理（HTTP 并发）
    middle_json, infer_result = vlm_doc_analyze(
        pdf_bytes_converted,
        image_writer=image_writer,
        backend=backend,
        server_url=server_url,
    )
    pdf_info = middle_json["pdf_info"]

    # 输出
    _process_output(
        pdf_info=pdf_info,
        pdf_bytes=pdf_bytes_converted,
        pdf_file_name=pdf_file_name,
        local_md_dir=local_md_dir,
        local_image_dir=local_image_dir,
        md_writer=md_writer,
        f_draw_layout_bbox=f_draw_layout_bbox,
        f_draw_span_bbox=False,  # 与原行为保持一致
        f_dump_orig_pdf=f_dump_orig_pdf,
        f_dump_md=f_dump_md,
        f_dump_content_list=f_dump_content_list,
        f_dump_middle_json=f_dump_middle_json,
        f_dump_model_output=f_dump_model_output,
        f_make_md_mode=f_make_md_mode,
        middle_json=middle_json,
        model_output=infer_result,
        is_pipeline=False
    )

    # 统计并上报
    seconds = time.perf_counter() - t0
    page_count = _extract_page_count(pdf_info, default=-1, pdf_bytes=pdf_bytes_converted)
    logger.info(f"[SwanLab] {pdf_file_name}: {page_count} pages, {seconds:.3f}s")
    _swan_log_metrics(pdf_file_name, page_count, seconds)

def do_parse(
    output_dir,
    pdf_file_names: list[str],
    pdf_bytes_list: list[bytes],
    p_lang_list: list[str],
    backend="pipeline",
    parse_method="auto",
    formula_enable=True,
    table_enable=True,
    server_url=None,
    f_draw_layout_bbox=True,
    f_draw_span_bbox=True,
    f_dump_md=True,
    f_dump_middle_json=True,
    f_dump_model_output=True,
    f_dump_orig_pdf=True,
    f_dump_content_list=True,
    f_make_md_mode=MakeMode.MM_MD,
    start_page_id=0,
    end_page_id=None,
    vlm_concurrency: int = 2,   # 仅对 vlm-* 有效的并发度
):
    if backend == "pipeline":
        # pipeline：保持串行（含转换）
        for idx, pdf_bytes in enumerate(pdf_bytes_list):
            pdf_bytes_list[idx] = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id)

        infer_results, all_image_lists, all_pdf_docs, lang_list, ocr_enabled_list = pipeline_doc_analyze(
            pdf_bytes_list, p_lang_list, parse_method=parse_method, formula_enable=formula_enable, table_enable=table_enable
        )

        for idx, model_list in enumerate(infer_results):
            t0 = time.perf_counter()
            model_json = copy.deepcopy(model_list)
            pdf_file_name = pdf_file_names[idx]
            local_image_dir, local_md_dir = prepare_env(output_dir, pdf_file_name, parse_method)
            image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(local_md_dir)

            images_list = all_image_lists[idx]
            pdf_doc = all_pdf_docs[idx]
            _lang = lang_list[idx]
            _ocr_enable = ocr_enabled_list[idx]
            middle_json = pipeline_result_to_middle_json(model_list, images_list, pdf_doc, image_writer, _lang, _ocr_enable, formula_enable)
            pdf_info = middle_json["pdf_info"]
            pdf_bytes = pdf_bytes_list[idx]

            _process_output(
                pdf_info, pdf_bytes, pdf_file_name, local_md_dir, local_image_dir,
                md_writer, f_draw_layout_bbox, f_draw_span_bbox, f_dump_orig_pdf,
                f_dump_md, f_dump_content_list, f_dump_middle_json, f_dump_model_output,
                f_make_md_mode, middle_json, model_json, is_pipeline=True
            )

            # 统计并上报
            seconds = time.perf_counter() - t0
            page_count = _extract_page_count(pdf_info, default=-1, pdf_bytes=pdf_bytes)
            logger.info(f"[SwanLab] {pdf_file_name}: {page_count} pages, {seconds:.3f}s")
            _swan_log_metrics(pdf_file_name, page_count, seconds)

    else:
        # vlm-* 分支：先串行完成 PDF 裁剪，再并发发起 HTTP 推理
        if backend.startswith("vlm-"):
            backend_name = backend[4:]
        else:
            backend_name = backend

        # 1) 串行预处理（读取+页范围裁剪）
        converted_bytes_list = []
        for idx, pdf_bytes in enumerate(pdf_bytes_list):
            converted = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id)
            converted_bytes_list.append(converted)

        # 2) 并发仅用于发 HTTP 请求与写出各自目录
        max_workers = max(1, int(vlm_concurrency))
        logger.info(f"VLM concurrency set to {max_workers} (HTTP 推理并发；读取/转换已串行完成)")
        futures = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for idx, pdf_bytes_converted in enumerate(converted_bytes_list):
                pdf_file_name = pdf_file_names[idx]
                fut = executor.submit(
                    _process_one_vlm_already_converted,
                    idx,
                    pdf_bytes_converted,
                    pdf_file_name,
                    output_dir,
                    server_url,
                    f_draw_layout_bbox,
                    f_dump_orig_pdf,
                    f_dump_md,
                    f_dump_content_list,
                    f_dump_middle_json,
                    f_dump_model_output,
                    f_make_md_mode,
                    backend_name,
                )
                futures.append(fut)

            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    logger.exception(e)

def parse_doc(
        path_list: list[Path],
        output_dir,
        lang="ch",
        backend="pipeline",
        method="auto",
        server_url=None,
        start_page_id=0,
        end_page_id=None,
        batch_size: int = 8,
        vlm_concurrency: int = 2,
        swan_project: str = "mineru-parse",
):
    """
    批次顺序加载；在 vlm-* 模式下，仅推理阶段并发；
    每本书处理结束后上报时长、页数、文件名到 SwanLab；
    额外计算平均耗时。
    """
    _swan_init(
        project=swan_project,
        config={
            "backend": backend,
            "method": method,
            "batch_size": batch_size,
            "vlm_concurrency": vlm_concurrency,
            "server_url": server_url,
        },
    )

    global_times = []  # 收集所有 PDF 的处理时间

    try:
        for batch_paths in _chunked(path_list, batch_size):
            file_name_list = []
            pdf_bytes_list = []
            lang_list = []

            # 串行读取文件
            for path in batch_paths:
                file_name = str(Path(path).stem)
                pdf_bytes = read_fn(path)
                file_name_list.append(file_name)
                pdf_bytes_list.append(pdf_bytes)
                lang_list.append(lang)

            # 捕获批处理前后耗时
            t_batch_start = time.perf_counter()

            # 执行本批次（内部会记录单本耗时）
            do_parse(
                output_dir=output_dir,
                pdf_file_names=file_name_list,
                pdf_bytes_list=pdf_bytes_list,
                p_lang_list=lang_list,
                backend=backend,
                parse_method=method,
                server_url=server_url,
                start_page_id=start_page_id,
                end_page_id=end_page_id,
                vlm_concurrency=vlm_concurrency,
            )

            t_batch_end = time.perf_counter()
            batch_seconds = t_batch_end - t_batch_start
            avg_seconds = batch_seconds / len(file_name_list)
            global_times.extend([avg_seconds] * len(file_name_list))

            logger.info(f"[SwanLab] 本批平均处理时间: {avg_seconds:.3f}s")

            # 同步平均值到 SwanLab
            if _SWAN_ENABLED:
                try:
                    swanlab.log({"avg_process_time_sec": avg_seconds})
                except Exception as e:
                    logger.warning(f"SwanLab 平均耗时上报失败: {e}")

            # 释放资源
            del file_name_list, pdf_bytes_list, lang_list
            import gc; gc.collect()

        # 所有批次结束后，计算整体平均耗时
        if global_times:
            total_avg = sum(global_times) / len(global_times)
            logger.info(f"[SwanLab] 全部文档平均处理时间: {total_avg:.3f}s")
            if _SWAN_ENABLED:
                try:
                    swanlab.log({"overall_avg_process_time_sec": total_avg})
                except Exception as e:
                    logger.warning(f"SwanLab 总平均耗时上报失败: {e}")

    except Exception as e:
        logger.exception(e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Parse PDF or image documents.")
    __dir__ = os.path.dirname(os.path.abspath(__file__))

    parser.add_argument(
        "--pdf_files_dir",
        type=str,
        default=os.path.join(__dir__, "relevant_books"),
        help="Path to directory containing PDF or image files (default: ./relevant_books)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(__dir__, "relevant_books_converted"),
        help="Path to directory for saving outputs (default: ./output)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="vlm-http-client",
        choices=["pipeline", "vlm-transformers", "vlm-vllm-engine", "vlm-http-client"],
        help="Backend mode to use (default: vlm-http-client)"
    )
    parser.add_argument(
        "--server_url",
        type=str,
        default="http://127.0.0.1:30000",
        help="Server URL for vlm-http-client backend (default: http://127.0.0.1:30000)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="并发的 PDF 数量，仅对 vlm-* 生效（默认 1）"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="每批加载的文档数（默认 8）"
    )
    parser.add_argument(
        "--swan_project",
        type=str,
        default="mineru-parse",
        help="SwanLab 项目名（默认 mineru-parse）"
    )

    args = parser.parse_args()

    pdf_files_dir = args.pdf_files_dir
    output_dir = args.output_dir

    pdf_suffixes = ["pdf"]
    image_suffixes = ["png", "jpeg", "jp2", "webp", "gif", "bmp", "jpg"]

    doc_path_list = []
    for doc_path in Path(pdf_files_dir).glob('*'):
        if guess_suffix_by_path(doc_path) in pdf_suffixes + image_suffixes:
            doc_path_list.append(doc_path)

    os.environ['MINERU_MODEL_SOURCE'] = "modelscope"

    parse_doc(
        doc_path_list,
        output_dir,
        backend=args.backend,
        server_url=args.server_url,
        batch_size=args.batch_size,
        vlm_concurrency=args.concurrency,
        swan_project=args.swan_project,
    )
