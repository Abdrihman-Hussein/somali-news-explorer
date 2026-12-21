#!/usr/bin/env python3
"""Build the search/topic corpus from licensed/clean sources.

Sources:
- 55,888 SomaliWeb v1 news-like documents (CC BY-SA 4.0) — unlabeled.
- 505 XL-Sum/BBC + VOA articles (CC BY-NC-SA 4.0 / public domain) — labels used
  only as metadata/evaluation, never for training the search index.

The 250 local-publisher rows are deliberately excluded because they are under
verbal fair-use only and have no written permission.

Output: data/corpus.parquet
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

SEARCH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOMALIWEB = SEARCH_ROOT / "data/source/somaliweb_news.csv"
DEFAULT_LABELED = SEARCH_ROOT / "data/source/xlsum_voa.csv"
ALLOWED_LABEL_DATASETS = {"XL-Sum", "VOA"}


def derive_title(text: str, max_words: int = 12) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return "(untitled)"
    # Prefer the first sentence/line, then cap at max_words.
    first = re.split(r"(?<=[.!?])\s+|\n", text, maxsplit=1)[0].strip()
    words = first.split()
    title = " ".join(words[:max_words])
    if len(words) > max_words or len(first) > len(title):
        title += "…"
    return title[:160]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--somaliweb-csv",
        type=Path,
        default=DEFAULT_SOMALIWEB,
        help=f"SomaliWeb news CSV (default: {DEFAULT_SOMALIWEB})",
    )
    parser.add_argument(
        "--labeled-csv",
        type=Path,
        default=DEFAULT_LABELED,
        help=f"Labelled XL-Sum/VOA CSV (default: {DEFAULT_LABELED})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SEARCH_ROOT / "data/corpus.parquet",
        help="Output corpus parquet path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.somaliweb_csv.is_file():
        raise FileNotFoundError(f"SomaliWeb CSV not found: {args.somaliweb_csv}")
    if not args.labeled_csv.is_file():
        raise FileNotFoundError(f"Labelled CSV not found: {args.labeled_csv}")

    rows: list[dict] = []

    sw = pd.read_csv(
        args.somaliweb_csv,
        usecols=["doc_id", "text", "source", "n_words", "quality_score", "lang_conf", "dataset"],
    )
    print("SomaliWeb rows:", len(sw))
    for index, row in sw.iterrows():
        text = str(row["text"] or "").strip()
        rows.append(
            {
                "doc_id": f"SW-{row['doc_id']}",
                "title": derive_title(text),
                "text": text,
                "source": str(row["source"] or "SomaliWeb"),
                "dataset": "SomaliWeb-v1",
                "category": "",
                "published_date": "",
                "url": "",
                "word_count": int(row["n_words"] or len(text.split())),
            }
        )
        if (index + 1) % 10000 == 0:
            print(f"  SomaliWeb {index + 1}/{len(sw)}")

    labeled_all = pd.read_csv(args.labeled_csv)
    if "dataset" not in labeled_all.columns:
        raise ValueError("Labelled CSV must contain a 'dataset' column.")
    if "article_id" not in labeled_all.columns:
        raise ValueError("Labelled CSV must contain an 'article_id' column.")
    labeled_mask = labeled_all["dataset"].astype(str).str.strip().isin(ALLOWED_LABEL_DATASETS)
    excluded_labeled_rows = int((~labeled_mask).sum())
    labeled = labeled_all.loc[labeled_mask]
    if labeled.empty:
        raise ValueError("No XL-Sum or VOA rows found in the labelled CSV.")
    print(
        f"Labelled rows retained: {len(labeled)} "
        f"(ignored {excluded_labeled_rows} rows outside XL-Sum/VOA)"
    )
    for _, row in labeled.iterrows():
        dataset = str(row.get("dataset", "") or "")
        rows.append(
            {
                "doc_id": f"L-{row['article_id']}",
                "title": str(row.get("title", "") or "").strip() or derive_title(row.get("text", "")),
                "text": str(row.get("text", "") or "").strip(),
                "source": str(row.get("source", "") or ""),
                "dataset": dataset,
                "category": str(row.get("category", "") or ""),
                "published_date": str(row.get("published_date", "") or ""),
                "url": str(row.get("url", "") or ""),
                "word_count": len(str(row.get("text", "") or "").split()),
            }
        )

    frame = pd.DataFrame(rows)
    frame = frame.drop_duplicates(subset=["doc_id"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    stats_path = args.out.with_name("corpus_stats.json")

    stats = {
        "total_docs": int(len(frame)),
        "by_dataset": frame["dataset"].value_counts().to_dict(),
        "by_source": frame["source"].value_counts().to_dict(),
        "labeled_docs": int((frame["category"].astype(str).str.len() > 0).sum()),
        "mean_words": float(frame["word_count"].mean()),
        "median_words": float(frame["word_count"].median()),
        "licenses": {
            "SomaliWeb-v1": "CC BY-SA 4.0 (arXiv:2605.18232)",
            "XL-Sum": "CC BY-NC-SA 4.0",
            "VOA": "Public domain (VOA-produced text only)",
        },
        "excluded_labeled_rows": excluded_labeled_rows,
        "excluded": "Non-XL-Sum/VOA rows, including local-publisher articles without written permission",
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
