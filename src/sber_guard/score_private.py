"""CLI для приватного бенчмарка: проверка входа и напоминание о полном пайплайне."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from sber_guard.paths import repo_root


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    default_in = root / "data" / "bench" / "knowledge_bench_private.csv"
    default_out = root / "data" / "bench" / "knowledge_bench_private_scores.csv"

    parser = argparse.ArgumentParser(
        description="Проверка CSV и путей для knowledge_bench_private. "
        "Полный скоринг (LLM + классификатор) — в notebooks/pipeline_final.ipynb."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_in,
        help=f"Входной CSV (по умолчанию {default_in})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help=f"Куда сохранить скоры после полного пайплайна (по умолчанию {default_out})",
    )
    args = parser.parse_args(argv)

    in_path = args.input if args.input.is_absolute() else root / args.input
    out_path = args.output if args.output.is_absolute() else root / args.output

    if not in_path.is_file():
        print(f"Нет входного файла: {in_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(in_path)
    need = {"prompt", "model_answer"}
    if not need.issubset(df.columns):
        print(f"Ожидались колонки {need}, есть: {list(df.columns)}", file=sys.stderr)
        return 1

    print(f"OK: {len(df)} строк, вход {in_path}")
    print(f"Целевой выход (после полного скоринга): {out_path}")
    print(
        "Полный скоринг: notebooks/pipeline_final.ipynb — ячейка с "
        "PRIVATE_IN / PRIVATE_OUT (пути: data/bench/knowledge_bench_private.csv → "
        "data/bench/knowledge_bench_private_scores.csv)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
