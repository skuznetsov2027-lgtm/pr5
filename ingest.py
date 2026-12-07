from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from app.documents import load_and_chunk_corpus
from app.index import VectorIndex


def main() -> None:
    load_dotenv()

    docs_dir = Path(os.getenv("DOCS_DIR", "docs"))
    index_path = Path(os.getenv("INDEX_PATH", "storage/index.npz"))
    model_name = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    chunk_size = int(os.getenv("CHUNK_SIZE", "450"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "80"))

    print(f"[1/3] Читання та поділ документів із '{docs_dir}'...")
    chunks = load_and_chunk_corpus(
        docs_dir=docs_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    print(f"      Отримано фрагментів: {len(chunks)}")

    print(f"[2/3] Обчислення ембедінгів моделлю '{model_name}'...")
    index = VectorIndex.build(chunks=chunks, model_name=model_name)

    print(f"[3/3] Збереження індексу у '{index_path}'...")
    index.save(index_path)
    print("Готово! Індекс успішно побудовано.")


if __name__ == "__main__":
    main()