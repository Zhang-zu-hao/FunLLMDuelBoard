#!/usr/bin/env python3
"""Fetch public papers, validate PDFs, and build a ranked reading collection."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parent
USER_AGENT = "LLMDB-literature-collection/1.0 (academic reading; low-rate requests)"


class MetadataParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, list[str]] = {}
        self.license_urls: list[str] = []
        self.abstract_parts: list[str] = []
        self.abstract_div_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div":
            if self.abstract_div_depth:
                self.abstract_div_depth += 1
            elif "acl-abstract" in attrs.get("class", "").split():
                self.abstract_div_depth = 1
        if tag == "meta":
            key = attrs.get("name") or attrs.get("property")
            if key and attrs.get("content"):
                self.meta.setdefault(key, []).append(attrs["content"])
        if tag == "a" and attrs.get("href", "").startswith((
            "http://creativecommons.org/", "https://creativecommons.org/",
            "http://arxiv.org/licenses/", "https://arxiv.org/licenses/",
        )):
            self.license_urls.append(attrs["href"])

    def handle_endtag(self, tag):
        if tag == "div" and self.abstract_div_depth:
            self.abstract_div_depth -= 1

    def handle_data(self, data):
        if self.abstract_div_depth:
            self.abstract_parts.append(data)

    def first(self, *keys):
        return next((self.meta[key][0] for key in keys if self.meta.get(key)), "")


def fetch(url: str, *, timeout=45) -> tuple[bytes, str, str]:
    last_error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), response.geturl(), response.headers.get("Content-Type", "")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Cannot fetch {url}: {last_error}")


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def get_metadata(selection: dict) -> dict:
    url = selection.get("page_url") or f"https://arxiv.org/abs/{selection['arxiv_id']}"
    payload, final_url, content_type = fetch(url)
    parser = MetadataParser()
    parser.feed(payload.decode("utf-8"))
    title = parser.first("citation_title", "og:title")
    if not title or normalize(selection["title_match"]) not in normalize(title):
        raise ValueError(f"Title mismatch: {selection['slug']}: {title!r}")
    version_url = parser.first("og:url") or final_url
    pdf_url = parser.first("citation_pdf_url") or selection.get("pdf_url", "")
    version = ""
    if selection.get("arxiv_id"):
        version = version_url.rstrip("/").split("/")[-1]
        if not re.fullmatch(re.escape(selection["arxiv_id"]) + r"(?:v\d+)?", version):
            version = selection["arxiv_id"]
        pdf_url = f"https://arxiv.org/pdf/{version}"
    if not pdf_url:
        raise ValueError(f"No public PDF URL for {title}")
    abstract = parser.first("citation_abstract")
    if not abstract and parser.abstract_parts:
        abstract = " ".join(" ".join(parser.abstract_parts).split())
        abstract = re.sub(r"^Abstract\s*", "", abstract)
    if not abstract and "arxiv.org" in url:
        abstract = parser.first("og:description")
    return {
        **selection,
        "title": title,
        "authors": [author for author in parser.meta.get("citation_author", []) if normalize(author)],
        "authors_raw": parser.meta.get("citation_author", []),
        "venue": parser.first("citation_conference_title", "citation_journal_title"),
        "publication_date": parser.first("citation_publication_date", "citation_date"),
        "revision_date": parser.first("citation_online_date"),
        "doi": parser.first("citation_doi") or selection.get("doi", ""),
        "abstract": abstract,
        "page_url": url,
        "resolved_page_url": final_url,
        "versioned_page_url": version_url,
        "arxiv_version": version,
        "pdf_url": pdf_url,
        "license_urls": list(dict.fromkeys(parser.license_urls)),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "page_content_type": content_type,
        "metadata_parser_version": 2,
    }


def extract_pdf(path: Path) -> tuple[int, list[str]]:
    from pypdf import PdfReader
    reader = PdfReader(path)
    if not reader.pages:
        raise ValueError(f"PDF has no pages: {path.name}")
    pages = [page.extract_text() or "" for page in reader.pages]
    if sum(len(page.strip()) for page in pages) < 200:
        raise ValueError(f"PDF text extraction is empty: {path.name}")
    return len(pages), pages


def download_paper(record: dict) -> dict:
    stem = f"{record['rank']:02d}_{record['slug']}"
    path = ROOT / f"{stem}.pdf"
    if path.exists():
        pdf = path.read_bytes()
        if not pdf.startswith(b"%PDF-"):
            raise ValueError(f"Refusing to overwrite invalid existing file: {path.name}")
        final_url = record.get("resolved_pdf_url", record["pdf_url"])
        content_type = "application/pdf"
    else:
        pdf, final_url, content_type = fetch(record["pdf_url"])
        if not pdf.startswith(b"%PDF-") or len(pdf) < 10000:
            raise ValueError(f"Not a real PDF: {record['pdf_url']} ({content_type})")
        partial = path.with_suffix(".pdf.part")
        partial.write_bytes(pdf)
        try:
            extract_pdf(partial)
        except Exception:
            partial.unlink()
            raise
        partial.rename(path)
    n_pages, pages = extract_pdf(path)
    fulltext = ROOT / f"{stem}.full.md"
    text = [
        f"# {record['title']}", "",
        f"Source: {record['versioned_page_url']}", "",
        f"Local PDF: [{path.name}]({path.name})", "",
        "This is automatically extracted PDF text, not an author-provided Markdown version. "
        "Reading order, equations, tables, ligatures, and figures may be imperfect. "
        "Use the original PDF for authoritative content and pagination.", "",
    ]
    for number, page in enumerate(pages, 1):
        text.extend([f"## PDF Page {number}", "", page.strip().replace("\x00", ""), ""])
    fulltext.write_text("\n".join(text), encoding="utf-8")
    return {
        **record, "pdf_file": path.name, "fulltext_file": fulltext.name,
        "note_file": f"{stem}.md", "pdf_bytes": len(pdf), "pdf_pages": n_pages,
        "pdf_sha256": hashlib.sha256(pdf).hexdigest(), "resolved_pdf_url": final_url,
        "download_content_type": content_type, "status": "validated",
        "downloaded_at_utc": record.get("downloaded_at_utc") or datetime.now(timezone.utc).isoformat(),
    }


def render_note(record):
    lines = [f"# {record['rank']:02d}. {record['title']}", "",
        f"- 相关性排序：{record['rank']}；相关性分数：{record['score']}/100（人工判断，非引用量或论文质量评分）。",
        f"- 分类：{record['category']}。",
        f"- 作者：{'; '.join(record['authors'])}。",
        f"- 官方页面：[{record['title']}]({record['page_url']})。",
        f"- 初始/发表日期：{record['publication_date'] or '见原始论文'}。",
    ]
    if record.get("arxiv_version"):
        lines.append(f"- 下载版本：[{record['arxiv_version']}]({record['versioned_page_url']})。")
    if record.get("doi"):
        lines.append(f"- DOI：[{record['doi']}](https://doi.org/{record['doi']})。")
    if record.get("venue"):
        lines.append(f"- 发表来源：{record['venue']}。")
    lines.extend([
        f"- 本地原始 PDF：[{record['pdf_file']}]({record['pdf_file']})（{record['pdf_pages']} 页）。",
        f"- 自动提取全文：[{record['fulltext_file']}]({record['fulltext_file']})。", "",
        "## 中文导读", "", record["summary_zh"], "",
        "## 与 LLMDB 的关系", "", record["relevance_zh"], "",
        "## 可落地的实验", "", record["experiment_zh"], "",
        "## 阅读边界", "", record["caution_zh"], "",
        "本文件的中文部分是项目定向阅读笔记，不是原论文全文翻译。"
        "下方摘要来自官方元数据；具体实验数值和结论以原始 PDF 为准。", "",
        "## 官方英文摘要", "", record["abstract"] or "官方页面没有可解析的摘要，请阅读原始 PDF。", "",
        "## 溯源", "",
        f"- 抓取时间（UTC）：{record['retrieved_at_utc']}。",
        f"- PDF SHA-256：`{record['pdf_sha256']}`。",
    ])
    if record.get("license_urls"):
        lines.append("- 官网版权/许可链接：" + "; ".join(record["license_urls"]) + "。")
    lines.extend(["- 公开可下载不等于允许任意再分发；请遵守论文官网版权及许可。", ""])
    (ROOT / record["note_file"]).write_text("\n".join(lines), encoding="utf-8")


def render_index(records):
    total_bytes = sum(record["pdf_bytes"] for record in records)
    lines = ["# LLMDB 相关文献：按项目相关性排序", "",
        f"整理日期：2026-09-14。收录 {len(records)} 篇独立论文，原始 PDF 共 {total_bytes / 1024**2:.1f} MiB。", "",
        "## 排序原则", "",
        "排序针对当前项目，而非论文影响力：优先棋类语言模型的走法与语言联合学习、"
        "中国象棋和解释生成；其次为棋类后训练、引擎教师、多棋种和多棋盘迁移；"
        "最后为搜索/自博弈及通用 LoRA、GRPO 方法。分数是人工相关性判断。", "",
        "项目定位依据当前 `train/learner/sft.py`、`train/replay/dataset.py`、"
        "`train/teacher.py`、`train/game_ir/prompts.py` 及研究计划："
        "Qwen2.5-7B LoRA + 四棋局面/棋谱/教师监督 + JSON 走法与中文聊天；"
        "GRPO、解释忠实性、跨棋种迁移作为后续研究方向，而非全部已验证能力。", "",
        "每篇都有三个文件：`.pdf` 为公开原始论文，`.md` 为中文项目导读和官方摘要，"
        "`.full.md` 为自动提取的英文 PDF 全文。全文提取可能丢失公式、图片和表格版式，"
        "不能替代原始 PDF，也不是作者发布的 Markdown 或中文全文翻译。", "",
        "## 阅读目录", "",
        "| 排名 | 论文 | 日期 | 分类 | 相关性 | 本地文件 |",
        "|---:|---|---|---|---:|---|",
    ]
    for record in records:
        title = record["title"].replace("|", "\\|")
        lines.append(f"| {record['rank']:02d} | {title} | {record['publication_date']} | "
            f"{record['category']} | {record['score']} | [PDF]({record['pdf_file']}) · "
            f"[中文导读]({record['note_file']}) · [全文 MD]({record['fulltext_file']}) |")
    lines.extend(["", "## 推荐阅读顺序", "",
        "先读排名前 7 篇，建立走法监督、中文解释和引擎奖励的直接对照；"
        "再读无搜索棋类 Transformer、多棋种迁移、状态跟踪与人类棋风；"
        "最后读搜索、自博弈与通用训练方法。", "",
        "优先实验：整局隔离的数据切分；动作/聊天分开统计 loss；规则 shield 的合法率；"
        "固定采样和搜索预算下的战术正确率/Elo；引擎验证解释忠实性；"
        "每棋种单独评测，避免国际象棋占比掩盖围棋和五子棋结果。", "",
        "## 检索范围", "",
        "从项目研究计划参考文献出发，补检索 arXiv 和 ACL Anthology；关键词包括 "
        "ChessGPT、LLM chess reasoning、Xiangqi-R1、LLM Gomoku、chess commentary、"
        "grounded chess reasoning、chess world model、multiple games variable board sizes。"
        "检索日期为 2026-09-14，包含已核实的 2026 年论文。", "",
        "纳入标准：公开原始 PDF；标题与官方元数据一致；与项目任务或训练/评测有具体关联。"
        "排除付费墙、无法核验标题、只有项目名但无论文的线索。"
        "同一论文的 arXiv/会议版只计一篇，例如 CCC 只收 NAACL 2025 版，ChessBench 只收一个版本。", "",
        "候选和补检索清单在两个 selection JSON 中保存，最终排序以 "
        "paper_selection_ranked.json、metadata.json 和文件名前缀为准。", "",
        "## 来源与复现", "",
        "- 仅使用 arXiv、ACL Anthology 等公开学术来源，不绕过登录或付费墙。",
        "- `metadata.json`：官方标题、作者、日期、版本、摘要、下载地址、页数和 SHA-256。",
        "- `references.bib`：可用于论文写作的 BibTeX（arXiv 项目按预印本记录，不能冒充会议最终版）。",
        "- `paper_selection.json`：人工选题、排序、相关性说明和实验建议。",
        "- `collect_papers.py`：低频串行抓取、标题核验、PDF 解析与索引生成脚本。",
        "- 重跑需要 Python 3 和 `pypdf`；可通过 `--parser-path` 使用临时安装目录，不必改训练环境。",
        "- 下载时间与许可证链接见每篇导读及 `metadata.json`；公开可访问不代表允许任意再分发。",
        "- 这是项目定向文献集，不是穷尽性系统综述；不收录未经核实的标题或重复 arXiv/会议版本。", "",
    ])
    (ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def render_bib(records):
    def escape(value):
        return str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    entries = []
    for record in records:
        fields = {"title": "{" + escape(record["title"]) + "}",
            "author": " and ".join(escape(author) for author in record["authors"]),
            "year": record["publication_date"][:4], "url": record["page_url"]}
        entry_type = "misc"
        if record.get("venue") and not record.get("arxiv_id"):
            entry_type = "inproceedings"
            fields["booktitle"] = escape(record["venue"])
        if record.get("arxiv_id"):
            fields.update({"archivePrefix": "arXiv", "eprint": record["arxiv_id"]})
        if record.get("doi"):
            fields["doi"] = record["doi"]
        entries.append("@" + entry_type + "{" + record["slug"].replace("-", "_") + ",\n" +
            "\n".join(f"  {key} = {{{value}}}," for key, value in fields.items()) + "\n}")
    (ROOT / "references.bib").write_text("\n\n".join(entries) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--offline-refresh", action="store_true",
        help="Re-extract existing PDFs and rebuild notes/index without network access.")
    parser.add_argument("--parser-path", default="")
    args = parser.parse_args()
    if args.parser_path:
        sys.path.insert(0, args.parser_path)
    selections = json.loads((ROOT / "paper_selection.json").read_text(encoding="utf-8"))
    extra_path = ROOT / "paper_selection_extra.json"
    if extra_path.exists():
        selections += json.loads(extra_path.read_text(encoding="utf-8"))
    selections.sort(key=lambda item: (-item["score"], item["rank"]))
    for number, selection in enumerate(selections, 1):
        selection["rank"] = number
    (ROOT / "paper_selection_ranked.json").write_text(
        json.dumps(selections, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    records = []
    errors = []
    cache_path = ROOT / "metadata.json"
    cache = {}
    if cache_path.exists():
        cache = {record["slug"]: record for record in json.loads(cache_path.read_text(encoding="utf-8"))}
    for selection in sorted(selections, key=lambda item: item["rank"]):
        try:
            record = cache.get(selection["slug"])
            if (not record or normalize(selection["title_match"]) not in normalize(record["title"])
                or ("aclanthology.org" in record["page_url"] and record.get("metadata_parser_version") != 2)):
                if args.offline_refresh:
                    raise ValueError(f"Missing validated metadata: {selection['slug']}")
                record = get_metadata(selection)
                time.sleep(1.5)
            else:
                record = {**record, **selection}
                record["authors"] = [author for author in record["authors"] if normalize(author)]
            if not args.metadata_only:
                if args.offline_refresh:
                    expected = ROOT / f"{selection['rank']:02d}_{selection['slug']}.pdf"
                    if not expected.exists():
                        raise ValueError(f"Missing local PDF: {expected.name}")
                record = download_paper(record)
                render_note(record)
                if not args.offline_refresh:
                    time.sleep(1.5)
            records.append(record)
            cache_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"rank": record["rank"], "title": record["title"],
                "authors": record["authors"], "date": record["publication_date"],
                "version": record["arxiv_version"], "pages": record.get("pdf_pages"),
                "abstract": record["abstract"] if args.metadata_only else ""}, ensure_ascii=False), flush=True)
        except Exception as exc:
            errors.append({"rank": selection["rank"], "slug": selection["slug"], "error": str(exc)})
            print(json.dumps(errors[-1], ensure_ascii=False), file=sys.stderr, flush=True)
    (ROOT / "collection_report.json").write_text(json.dumps({
        "selected": len(selections), "collected": len(records), "errors": errors,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.metadata_only:
        validated = [record for record in records if record.get("status") == "validated"]
        render_index(validated)
        render_bib(validated)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
