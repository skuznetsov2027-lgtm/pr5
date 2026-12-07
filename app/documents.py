from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

META_KEY_MAP = {
    "назва": "title",
    "title": "title",
    "категорія": "category",
    "category": "category",
    "товар": "product",
    "product": "product",
    "аудиторія": "audience",
    "audience": "audience",
    "дата редакції": "updated_at",
    "дата": "updated_at",
    "updated_at": "updated_at",
    "статус": "status",
    "status": "status",
}


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    title: str
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_document(file_path: Path, base_dir: Path) -> tuple[dict[str, Any], str]:
    raw = file_path.read_text(encoding="utf-8")
    rel_source = str(file_path.relative_to(base_dir)).replace("\\", "/")

    metadata: dict[str, Any] = {
        "title": file_path.stem,
        "category": "Загальне",
        "product": "Не вказано",
        "audience": "Клієнти",
        "updated_at": "Не вказано",
        "status": "Чинний",
    }

    body = raw.strip()

    # Варіант 1: YAML frontmatter (--- ... ---)
    frontmatter_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
    if frontmatter_match:
        header_block, body = frontmatter_match.group(1), frontmatter_match.group(2).strip()
        for line in header_block.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                norm_key = META_KEY_MAP.get(k.strip().lower())
                if norm_key:
                    metadata[norm_key] = v.strip().strip('"').strip("'")
    else:
        # Варіант 2: Блок метаданих на початку документа у форматі "Ключ: Значення"
        lines = raw.splitlines()
        body_start = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                if i > 0:
                    body_start = i + 1
                    break
                continue
            if ":" in stripped and not stripped.startswith("#"):
                k, v = stripped.split(":", 1)
                norm_key = META_KEY_MAP.get(k.strip().lower())
                if norm_key:
                    metadata[norm_key] = v.strip()
                    body_start = i + 1
                    continue
            break
        if body_start > 0:
            body = "\n".join(lines[body_start:]).strip()

    return metadata, body, rel_source


def split_into_chunks(
    text: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[str]:
    if not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            # Розбиття занадто довгого абзацу ковзним вікном по словах
            words = para.split()
            buf: list[str] = []
            buf_len = 0
            for word in words:
                if buf_len + len(word) + 1 > chunk_size and buf:
                    chunk_str = " ".join(buf)
                    chunks.append(chunk_str)
                    overlap_words = chunk_str[-chunk_overlap:].split()
                    buf = overlap_words + [word]
                    buf_len = sum(len(w) + 1 for w in buf)
                else:
                    buf.append(word)
                    buf_len += len(word) + 1
            if buf:
                current = " ".join(buf)
            continue

        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current.strip())
            overlap_prefix = current[-chunk_overlap:].strip() if current and chunk_overlap > 0 else ""
            current = f"{overlap_prefix}\n{para}".strip() if overlap_prefix else para

    if current:
        chunks.append(current.strip())

    return chunks


def load_and_chunk_corpus(
    docs_dir: Path,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"Папку з документами не знайдено: {docs_dir}")

    all_chunks: list[Chunk] = []
    files = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )

    for file_path in files:
        metadata, body, rel_source = parse_document(file_path, docs_dir)
        title = str(metadata.get("title", file_path.stem))
        raw_chunks = split_into_chunks(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        for idx, text in enumerate(raw_chunks):
            all_chunks.append(
                Chunk(
                    chunk_id=f"{rel_source}::chunk_{idx}",
                    text=text,
                    source=rel_source,
                    title=title,
                    metadata=dict(metadata),
                )
            )

    return all_chunks