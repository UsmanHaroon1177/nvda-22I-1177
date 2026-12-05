"""DVC `prepare` stage: extract the contract-shaped NVDA CSV from the raw multi-stock file.

    python -m nvda.prepare --src data/raw/all_stocks_5yr.csv --dst data/nvda.csv [--until 2017-02-07]
"""
import argparse
import json

from .data import extract_symbol_csv, file_sha256


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--until", default=None, help="inclusive last date (for an earlier snapshot)")
    a = ap.parse_args(argv)
    df = extract_symbol_csv(a.src, a.dst, until=a.until)
    print(json.dumps({"rows": len(df), "first": df["date"].min(), "last": df["date"].max(),
                      "sha256": file_sha256(a.dst)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
