"""SQLite 元数据：从 data/docs 生成 notes / sections 表，供 Agent 的 SQL 工具查询。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path

from .chunker import extract_document_title
from .config import ROOT
from .loader import load_documents

DEFAULT_DB_PATH = ROOT / "data" / "agent.db"

H2_RE = re.compile(r"^##\s+(.*)$")


def _char_count(text: str) -> int:
    """非空白字符数（含 Markdown 标记）。"""
    return len(re.sub(r"\s+", "", text))


def parse_h2_sections(text: str) -> list[tuple[str, str]]:
    """按二级标题（##）切分，返回 (heading, content)。三级标题保留在内容里。"""
    sections: list[tuple[str, str]] = []
    current_heading = "正文"
    current_lines: list[str] = []
    seen_h2 = False

    for line in text.splitlines():
        match = H2_RE.match(line)
        if match:
            content = "\n".join(current_lines).strip()
            if content and (seen_h2 or any(item.strip() for item in current_lines)):
                sections.append((current_heading, content))
            current_heading = match.group(1).strip()
            current_lines = []
            seen_h2 = True
        elif line.startswith("# "):
            # 跳过文档一级标题
            continue
        else:
            current_lines.append(line)

    content = "\n".join(current_lines).strip()
    if content:
        sections.append((current_heading, content))
    return sections


def docs_fingerprint(docs_dir: Path) -> str:
    documents = load_documents(docs_dir)
    payload = [
        [document.source, hashlib.sha256(document.text.encode("utf-8")).hexdigest()]
        for document in documents
    ]
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _db_uri(db_path: Path) -> str:
    return f"{db_path.resolve().as_uri()}?mode=ro"


def ensure_database(docs_dir: Path, db_path: Path | None = None) -> Path:
    """确保 SQLite 数据库存在且与当前文档一致；不一致则重建。"""
    db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
    docs_dir = Path(docs_dir)
    fingerprint = docs_fingerprint(docs_dir)

    if db_path.exists():
        try:
            connection = sqlite3.connect(_db_uri(db_path), uri=True, timeout=5)
            try:
                row = connection.execute(
                    "SELECT value FROM meta WHERE key = 'docs_fingerprint'"
                ).fetchone()
                if row and row[0] == fingerprint:
                    return db_path
            finally:
                connection.close()
        except sqlite3.Error:
            pass

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    connection = sqlite3.connect(tmp_path)
    try:
        connection.executescript(
            """
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE notes (
                id INTEGER PRIMARY KEY,
                filename TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                section_count INTEGER NOT NULL
            );
            CREATE TABLE sections (
                id INTEGER PRIMARY KEY,
                note_id INTEGER NOT NULL REFERENCES notes(id),
                seq INTEGER NOT NULL,
                heading TEXT NOT NULL,
                char_count INTEGER NOT NULL
            );
            """
        )

        documents = load_documents(docs_dir)
        for note_id, document in enumerate(documents, 1):
            title = extract_document_title(document)
            sections = parse_h2_sections(document.text)
            connection.execute(
                "INSERT INTO notes (id, filename, title, char_count, section_count) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    note_id,
                    document.source,
                    title,
                    _char_count(document.text),
                    len(sections),
                ),
            )
            for seq, (heading, content) in enumerate(sections, 1):
                connection.execute(
                    "INSERT INTO sections (note_id, seq, heading, char_count) "
                    "VALUES (?, ?, ?, ?)",
                    (note_id, seq, heading, _char_count(content)),
                )
        connection.execute(
            "INSERT INTO meta (key, value) VALUES ('docs_fingerprint', ?)",
            (fingerprint,),
        )
        connection.commit()
    finally:
        connection.close()

    os.replace(tmp_path, db_path)
    return db_path
