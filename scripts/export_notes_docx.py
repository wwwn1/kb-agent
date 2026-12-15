#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 data/docs 下的 Markdown 笔记导出为排版好的 Word 备份。

用法：
    python scripts/export_notes_docx.py
    python scripts/export_notes_docx.py --docs data/docs -o data/docs/知识库笔记合集.docx

依赖：python-docx
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = ROOT / "data" / "docs"
DEFAULT_OUTPUT_NAME = "知识库笔记合集.docx"

# 建议的阅读顺序；不在列表里的新文档会排在后面
ORDER = [
    "rag-basics.md",
    "embedding-vector-db.md",
    "chunking-strategies.md",
    "prompt-engineering.md",
    "deepseek-api.md",
    "langchain-llamaindex.md",
    "agent-react.md",
    "agent-memory.md",
    "hallucination-citations.md",
    "evaluation.md",
]

INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")
CJK_RE = re.compile(r"[一-鿿]")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
ORDERED_RE = re.compile(r"^(\d+)[.)]\s+(.*)$")

FONT_ASCII = "Calibri"
FONT_CJK = "微软雅黑"
ACCENT = "0F4C81"
ACCENT_DARK = "1F3B57"


# ---------------------------------------------------------------------------
# 基础样式
# ---------------------------------------------------------------------------

def set_style_fonts(style, ascii_font: str = FONT_ASCII, cjk_font: str = FONT_CJK) -> None:
    style.font.name = ascii_font
    rpr = style.element.rPr
    if rpr is None:
        return
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), cjk_font)


def set_run_fonts(run, ascii_font: str = FONT_ASCII, cjk_font: str = FONT_CJK) -> None:
    run.font.name = ascii_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), cjk_font)


def shade_paragraph(paragraph, fill: str = "F2F3F5") -> None:
    ppr = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    ppr.append(shading)


def configure_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    set_style_fonts(normal)
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(4)

    heading_specs = [
        ("Heading 1", 18, ACCENT, 18, 8),
        ("Heading 2", 14, ACCENT_DARK, 12, 4),
        ("Heading 3", 12, "333333", 8, 3),
    ]
    for name, size, color, before, after in heading_specs:
        style = doc.styles[name]
        set_style_fonts(style)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    title = doc.styles["Title"]
    set_style_fonts(title)
    title.font.size = Pt(26)
    title.font.bold = True
    title.font.color.rgb = RGBColor.from_string(ACCENT)

    for style_name in ("List Bullet", "List Number", "Quote"):
        try:
            style = doc.styles[style_name]
        except KeyError:
            continue
        set_style_fonts(style)
        style.font.size = Pt(10.5)
        if style_name == "Quote":
            style.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            style.paragraph_format.left_indent = Cm(0.6)


def add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    run.font.size = Pt(8)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def configure_page(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header_run = header.add_run("RAG / Agent 开发知识库笔记")
    header_run.font.size = Pt(8)
    header_run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    set_run_fonts(header_run)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    prefix = footer.add_run("第 ")
    prefix.font.size = Pt(8)
    set_run_fonts(prefix)
    add_page_number_field(footer)
    suffix = footer.add_run(" 页")
    suffix.font.size = Pt(8)
    set_run_fonts(suffix)


# ---------------------------------------------------------------------------
# Markdown -> docx
# ---------------------------------------------------------------------------

def add_inline_runs(paragraph, text: str) -> None:
    position = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > position:
            paragraph.add_run(text[position:match.start()])
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_fonts(run, "Consolas", FONT_CJK)
            run.font.size = Pt(9)
        position = match.end()
    if position < len(text):
        paragraph.add_run(text[position:])


def add_text_paragraph(doc: Document, text: str, style_name: str | None = None):
    if style_name:
        try:
            paragraph = doc.add_paragraph(style=style_name)
        except KeyError:
            paragraph = doc.add_paragraph()
    else:
        paragraph = doc.add_paragraph()
    add_inline_runs(paragraph, text)
    return paragraph


def add_heading(doc: Document, text: str, level: int):
    paragraph = doc.add_paragraph(style=f"Heading {min(level, 3)}")
    add_inline_runs(paragraph, text)
    return paragraph


def add_code_block(doc: Document, lines: list[str]) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.4)
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.15
    shade_paragraph(paragraph)
    run = paragraph.add_run("\n".join(lines))
    set_run_fonts(run, "Consolas", FONT_CJK)
    run.font.size = Pt(9)


def is_cjk(char: str) -> bool:
    return bool(CJK_RE.match(char))


def join_lines(lines: list[str]) -> str:
    result = ""
    for line in lines:
        if not result:
            result = line
        elif is_cjk(result[-1]) or is_cjk(line[0]):
            result += line
        else:
            result += " " + line
    return result


def split_title(text: str) -> tuple[str, list[str]]:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("# "):
            return line[2:].strip(), lines[index + 1 :]
    return "未命名", lines


def add_markdown_body(doc: Document, lines: list[str]) -> None:
    paragraph_lines: list[str] = []
    code_lines: list[str] = []
    in_code = False
    ordered_counter = 0

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            add_text_paragraph(doc, join_lines(paragraph_lines))
            paragraph_lines = []

    for raw in lines:
        stripped = raw.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            ordered_counter = 0
            if in_code:
                add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue

        if in_code:
            code_lines.append(raw.rstrip())
            continue

        if not stripped:
            flush_paragraph()
            ordered_counter = 0
            continue

        heading = HEADING_RE.match(stripped)
        if heading:
            flush_paragraph()
            ordered_counter = 0
            level = len(heading.group(1))
            add_heading(doc, heading.group(2).strip(), level=level if level > 1 else 2)
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            flush_paragraph()
            ordered_counter = 0
            add_text_paragraph(doc, stripped[2:].strip(), style_name="List Bullet")
            continue

        ordered = ORDERED_RE.match(stripped)
        if ordered:
            flush_paragraph()
            ordered_counter += 1
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.75)
            paragraph.paragraph_format.first_line_indent = Cm(-0.4)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.add_run(f"{ordered_counter}. ")
            add_inline_runs(paragraph, ordered.group(2))
            continue

        if stripped.startswith("> "):
            flush_paragraph()
            ordered_counter = 0
            add_text_paragraph(doc, stripped[2:].strip(), style_name="Quote")
            continue

        ordered_counter = 0
        paragraph_lines.append(stripped)

    flush_paragraph()
    if in_code and code_lines:
        add_code_block(doc, code_lines)


# ---------------------------------------------------------------------------
# 组装文档
# ---------------------------------------------------------------------------

def load_notes(docs_dir: Path) -> list[tuple[str, str, list[str]]]:
    files = sorted(docs_dir.glob("*.md"))
    order_index = {name: index for index, name in enumerate(ORDER)}
    files.sort(key=lambda path: (order_index.get(path.name, len(ORDER)), path.name))

    notes: list[tuple[str, str, list[str]]] = []
    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title, body_lines = split_title(text)
        notes.append((path.name, title, body_lines))
    return notes


def add_cover(doc: Document, notes: list[tuple[str, str, list[str]]]) -> None:
    for _ in range(5):
        doc.add_paragraph()

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("RAG / Agent 开发知识库笔记")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run("kb-agent 项目语料合集")
    subtitle_run.font.size = Pt(14)
    subtitle_run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    set_run_fonts(subtitle_run)

    count = doc.add_paragraph()
    count.alignment = WD_ALIGN_PARAGRAPH.CENTER
    count_run = count.add_run(f"共 {len(notes)} 篇 · 2026-12-15")
    count_run.font.size = Pt(10.5)
    count_run.font.color.rgb = RGBColor(0x77, 0x77, 0x77)
    set_run_fonts(count_run)

    doc.add_paragraph()
    intro = doc.add_paragraph()
    intro.alignment = WD_ALIGN_PARAGRAPH.CENTER
    intro_run = intro.add_run(
        "内容覆盖 RAG 基础、Embedding 与向量库、文本切分、Prompt 工程、"
        "DeepSeek API、LangChain / LlamaIndex / LangGraph、ReAct 与工具调用、"
        "Agent 记忆、幻觉与引用溯源、RAG 评估。"
    )
    intro_run.font.size = Pt(10)
    intro_run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    set_run_fonts(intro_run)

    doc.add_page_break()


def add_toc(doc: Document, notes: list[tuple[str, str, list[str]]]) -> None:
    add_heading(doc, "目录", 1)
    for index, (_, title, _) in enumerate(notes, 1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(8)
        number_run = paragraph.add_run(f"{index:02d}   ")
        number_run.bold = True
        number_run.font.color.rgb = RGBColor.from_string(ACCENT)
        paragraph.add_run(title)
    doc.add_page_break()


def build_document(notes: list[tuple[str, str, list[str]]]) -> Document:
    doc = Document()
    configure_styles(doc)
    configure_page(doc)

    doc.core_properties.title = "RAG / Agent 开发知识库笔记"
    doc.core_properties.author = "程思源"
    doc.core_properties.subject = "kb-agent 项目知识库语料"
    doc.core_properties.comments = "由 scripts/export_notes_docx.py 自动生成"

    add_cover(doc, notes)
    add_toc(doc, notes)

    for index, (_, title, body_lines) in enumerate(notes, 1):
        if index > 1:
            doc.add_page_break()
        add_heading(doc, f"{index:02d}  {title}", 1)
        add_markdown_body(doc, body_lines)

    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出 Markdown 笔记为 Word 备份")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS, help="Markdown 笔记目录")
    parser.add_argument("-o", "--output", type=Path, default=None, help="输出 .docx 路径")
    args = parser.parse_args(argv)

    docs_dir: Path = args.docs
    if not docs_dir.exists():
        print(f"[错误] 目录不存在：{docs_dir}")
        return 1

    notes = load_notes(docs_dir)
    if not notes:
        print(f"[错误] 没有找到 Markdown 文件：{docs_dir}")
        return 1

    output: Path = args.output or (docs_dir / DEFAULT_OUTPUT_NAME)
    output.parent.mkdir(parents=True, exist_ok=True)

    document = build_document(notes)
    document.save(output)

    size_kb = output.stat().st_size / 1024
    print(f"[OK] 已导出 {len(notes)} 篇笔记：{output}（{size_kb:.1f} KB）")
    for index, (filename, title, _) in enumerate(notes, 1):
        print(f"  {index:02d}  {title}  <- {filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
