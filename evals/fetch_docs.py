"""Download the public filings the golden set is written against (not committed to the repo)."""

import urllib.request
from pathlib import Path

DOCS = {
    "Apple_2023.pdf": "https://s2.q4cdn.com/470004039/files/doc_earnings/2023/q4/filing/_10-K-Q4-2023-As-Filed.pdf",
    "Tesla_2023.pdf": "https://ir.tesla.com/_flysystem/s3/sec/000162828024002390/tsla-20231231-gen.pdf",
}
TARGET = Path(__file__).resolve().parents[1] / "data" / "eval_docs"


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, url in DOCS.items():
        path = TARGET / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        print(path)


if __name__ == "__main__":
    main()
