"""Rebuild the English Qdrant v2 evaluation corpus from a fixed revision."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "data/eval/qdrant_v2"
REVISION = "77ec3f5884ae59a59fa96e2711209e6f0a3f238a"
BASE_URL = f"https://raw.githubusercontent.com/qdrant/landing_page/{REVISION}"


def fetch(source: str) -> tuple[str, str]:
    url = f"{BASE_URL}/qdrant-landing/content/documentation/{source}"
    with urlopen(url, timeout=30) as response:
        text = response.read().decode("utf-8")
    if text.startswith("---\n"):
        text = text.split("\n---\n", 1)[1]
    # Hugo directives depend on the site renderer. Keep source prose and inline code.
    text = re.sub(r"\{\{(?:<.*?>|%.*?%)\}\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return source, text


def main() -> None:
    sources = (ROOT / "sources.txt").read_text().splitlines()
    with ThreadPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(fetch, sources))
    for source, text in pages:
        path = ROOT / "corpus" / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"Fetched {len(pages)} pages at {REVISION} into {ROOT / 'corpus'}")


if __name__ == "__main__":
    main()
