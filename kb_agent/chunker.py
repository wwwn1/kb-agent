"""切分：先按 Markdown 标题，再按窗口切块。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.M)
SENTENCE_SEPARATORS = ("。", "！", "？", "\n", "；", ". ", "! ", "? ", "; ")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str
    title: str = ""


def extract_document_title(doc: Document) -> str:
    match = TITLE_RE.search(doc.text)
    if match:
        return match.group(1).strip()
    filename = doc.source.rsplit("/", 1)[-1]
    return filename.rsplit(".", 1)[0]


def split_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切段，返回 (heading, content)。"""
    sections: list[tuple[str, str]] = []
    heading = ""
    lines: list[str] = []

    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            content = "\n".join(lines).strip()
            if content:
                sections.append((heading, content))
            heading = match.group(2).strip()
            lines = []
        else:
            lines.append(line)

    content = "\n".join(lines).strip()
    if content:
        sections.append((heading, content))
    return sections


def window_split(text: str, max_chars: int = 500, overlap: int = 80) -> list[str]:
    """按字符窗口切分，尽量在句子边界断开。"""
    normalized = re.sub(r"\n{2,}", "\n", text).strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + max_chars, len(normalized))
        if end < len(normalized):
            boundary_start = start + max_chars // 2
            best = -1
            for separator in SENTENCE_SEPARATORS:
                position = normalized.rfind(separator, boundary_start, end)
                if position > best:
                    best = position + len(separator)
            if best > start:
                end = best

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """文档标题 + 章节标题一起参与检索：很多关键信息写在标题里。"""
    parts = [part for part in (chunk.title, chunk.heading, chunk.text) if part]
    return "\n".join(parts)


def chunk_document(doc: Document, max_chars: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    title = extract_document_title(doc)
    for heading, section in split_sections(doc.text):
        for piece in window_split(section, max_chars=max_chars, overlap=overlap):
            index += 1
            chunks.append(
                Chunk(
                    id=f"{doc.source}#{index}",
                    source=doc.source,
                    heading=heading or "正文",
                    text=piece,
                    title=title,
                )
            )
    return chunks
