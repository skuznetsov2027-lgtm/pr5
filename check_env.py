from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    docs_dir = Path(os.getenv("DOCS_DIR", "docs"))
    index_path = Path(os.getenv("INDEX_PATH", "storage/index.npz"))

    files = list(docs_dir.rglob("*.md")) + list(docs_dir.rglob("*.txt")) if docs_dir.exists() else []
    print(f"Папка docs/: {'ОК' if docs_dir.exists() else 'ВІДСУТНЯ'} (документів: {len(files)})")
    print(f"Індекс ({index_path}): {'ГОТОВИЙ' if index_path.exists() else 'НЕ ПОБУДОВАНИЙ (запустіть python ingest.py)'}")


if __name__ == "__main__":
    main()