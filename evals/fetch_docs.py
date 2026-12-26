"""Download the public filings the golden set is written against (not committed to the repo)."""

import urllib.request
from pathlib import Path

DOCS = {
    "Apple_2023.pdf": "https://s2.q4cdn.com/470004039/files/doc_earnings/2023/q4/filing/_10-K-Q4-2023-As-Filed.pdf",
    "Tesla_2023.pdf": "https://ir.tesla.com/_flysystem/s3/sec/000162828024002390/tsla-20231231-gen.pdf",
    "Microsoft_2023.pdf": "https://www.annualreports.com/HostedData/AnnualReportArchive/m/NASDAQ_MSFT_2023.pdf",
    "NVIDIA_2024.pdf": "https://s201.q4cdn.com/141608511/files/doc_financials/2024/ar/NVIDIA-2024-Annual-Report.pdf",
}
TARGET = Path(__file__).resolve().parents[1] / "data" / "eval_docs"


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, url in DOCS.items():
        path = TARGET / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=600) as response:
                data = response.read()
            if not data.startswith(b"%PDF"):
                raise SystemExit(f"{name}: the server did not return a PDF; download it by hand into {TARGET}")
            path.write_bytes(data)
        print(path, flush=True)


if __name__ == "__main__":
    main()
