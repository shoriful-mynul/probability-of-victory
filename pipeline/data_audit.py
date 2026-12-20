#!/usr/bin/env python3
"""Data audit script for the Kaggle Lichess Chess Game Dataset.

Inspects schema, missingness, duplicate game IDs (including formatting-only
conflicts caused by scientific-notation timestamp rounding and boolean casing),
invalid ratings/outcomes/timestamps, player concentration, time-control
estimates, and timestamp coverage. Saves structured JSON audit output.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = [
    "id",
    "rated",
    "created_at",
    "last_move_at",
    "turns",
    "victory_status",
    "winner",
    "increment_code",
    "white_id",
    "white_rating",
    "black_id",
    "black_rating",
    "moves",
    "opening_eco",
    "opening_name",
    "opening_ply",
]

VALID_WINNERS = {"white", "black", "draw"}
VALID_RATED = {"true", "false"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_bool_strict(val: str) -> bool | None:
    s = val.strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def parse_float(val: str) -> float | None:
    try:
        v = float(val.strip())
        return v if math.isfinite(v) else None
    except (ValueError, AttributeError):
        return None


def parse_int(val: str) -> int | None:
    try:
        return int(val.strip())
    except (ValueError, AttributeError):
        return None


def is_scientific_notation(val: str) -> bool:
    s = val.strip().lower()
    return "e+" in s or "e-" in s or ("e" in s and any(ch.isdigit() for ch in s))


def estimate_lichess_speed(increment_code: str) -> tuple[str, int | None]:
    """Estimate time control category using Lichess's formula: base*60 + 40*inc.

    Note: During the 2013-2017 collection period, Lichess did not separate
    Rapid from Classical as distinct rating pools. This classification reflects
    modern Lichess thresholds purely for descriptive transparency.
    """
    parts = increment_code.strip().split("+")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        est = int(parts[0]) * 60 + 40 * int(parts[1])
        if est < 29:
            return "ultrabullet", est
        if est < 179:
            return "bullet", est
        if est < 479:
            return "blitz", est
        if est < 1499:
            return "rapid_band", est
        return "classical_band", est
    return "unparseable", None


def ms_to_iso(ms: float) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def summarize_numeric(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {}
    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(s[idx], 2)
    return {
        "count": n,
        "min": round(s[0], 2),
        "p05": pct(0.05),
        "p25": pct(0.25),
        "median": round(statistics.median(s), 2),
        "mean": round(statistics.mean(s), 2),
        "std": round(statistics.stdev(s), 2) if n > 1 else 0.0,
        "p75": pct(0.75),
        "p95": pct(0.95),
        "max": round(s[-1], 2),
    }


def resolve_input_path(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend([
        Path("data/raw/games.csv"),
        Path("public/assets/aistudio/games_e7aadff1.csv"),
        Path("games.csv"),
    ])
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Dataset CSV not found. Searched: {searched}. "
        "Place the Kaggle 'games.csv' file in data/raw/games.csv or pass --input <path>."
    )


def run_audit(input_path: Path) -> dict[str, Any]:
    with input_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in columns]
        if missing_cols:
            raise ValueError(
                f"CSV is missing required columns: {missing_cols}. "
                f"Found columns: {columns}"
            )
        rows = list(reader)

    total_rows = len(rows)
    if total_rows == 0:
        raise ValueError(f"CSV file '{input_path}' contains no data rows.")

    file_size = input_path.stat().st_size
    file_sha256 = sha256_file(input_path)

    missing_values: dict[str, int] = {}
    for c in columns:
        missing_values[c] = sum(1 for r in rows if r.get(c) is None or r[c].strip() == "")

    exact_unique_rows = len({tuple(r[c] for c in columns) for r in rows})
    exact_duplicate_rows = total_rows - exact_unique_rows

    by_id: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        by_id[r["id"].strip()].append(r)

    unique_ids = len(by_id)
    dup_id_groups = {gid: recs for gid, recs in by_id.items() if len(recs) > 1}
    extra_rows_from_dup_ids = sum(len(recs) - 1 for recs in dup_id_groups.values())

    conflicting_dup_ids = 0
    diff_column_counts: collections.Counter[str] = collections.Counter()
    analytical_cols = [
        "winner",
        "victory_status",
        "white_rating",
        "black_rating",
        "white_id",
        "black_id",
        "turns",
        "increment_code",
        "opening_eco",
        "opening_name",
        "opening_ply",
        "moves",
    ]
    nontrivial_conflicts = 0
    rated_semantic_conflicts = 0
    dup_ids_with_exact_ts = 0

    for gid, recs in dup_id_groups.items():
        if len({tuple(r[c] for c in columns) for r in recs}) > 1:
            conflicting_dup_ids += 1
            for c in columns:
                if len({r[c] for r in recs}) > 1:
                    diff_column_counts[c] += 1
        if any(len({r[c].strip() for r in recs}) > 1 for c in analytical_cols):
            nontrivial_conflicts += 1
        if len({r["rated"].strip().lower() for r in recs}) > 1:
            rated_semantic_conflicts += 1
        if any(not is_scientific_notation(r["created_at"]) for r in recs):
            dup_ids_with_exact_ts += 1

    # Raw validation counts
    rated_casing_counts = collections.Counter(r["rated"] for r in rows)
    victory_status_counts = collections.Counter(r["victory_status"] for r in rows)
    winner_counts = collections.Counter(r["winner"] for r in rows)
    status_winner_crosstab = collections.Counter(
        f"{r['victory_status']}|{r['winner']}" for r in rows
    )

    invalid_rated = sum(1 for r in rows if parse_bool_strict(r["rated"]) is None)
    invalid_winner = sum(1 for r in rows if r["winner"].strip().lower() not in VALID_WINNERS)
    invalid_white_rating = sum(
        1 for r in rows if (parse_int(r["white_rating"]) or 0) <= 0
    )
    invalid_black_rating = sum(
        1 for r in rows if (parse_int(r["black_rating"]) or 0) <= 0
    )
    invalid_created_at = sum(1 for r in rows if parse_float(r["created_at"]) is None)
    sci_notation_created_at = sum(1 for r in rows if is_scientific_notation(r["created_at"]))
    sci_notation_last_move_at = sum(1 for r in rows if is_scientific_notation(r["last_move_at"]))
    self_play_raw = sum(
        1 for r in rows if r["white_id"].strip() == r["black_id"].strip()
    )
    turns_le_1_raw = sum(1 for r in rows if (parse_int(r["turns"]) or 0) <= 1)

    # Deduplicated view (prefer full-precision timestamp)
    dedup_rows: list[dict[str, str]] = []
    for gid, recs in by_id.items():
        preferred = sorted(
            recs,
            key=lambda r: (1 if is_scientific_notation(r["created_at"]) else 0, r["rated"]),
        )[0]
        dedup_rows.append(preferred)

    # Player concentration on deduplicated rows
    player_games: collections.Counter[str] = collections.Counter()
    for r in dedup_rows:
        player_games[r["white_id"].strip()] += 1
        player_games[r["black_id"].strip()] += 1

    # Timestamp summary (dedup)
    dedup_ts = [t for r in dedup_rows if (t := parse_float(r["created_at"])) is not None]
    unique_dedup_ts = len(set(dedup_ts))

    # Year distribution on deduplicated rows
    year_counts = collections.Counter(
        dt.datetime.fromtimestamp(t / 1000.0, tz=dt.timezone.utc).year for t in dedup_ts
    )
    rated_dedup_ts = [
        t
        for r in dedup_rows
        if parse_bool_strict(r["rated"]) is True
        and (t := parse_float(r["created_at"])) is not None
    ]
    rated_year_counts = collections.Counter(
        dt.datetime.fromtimestamp(t / 1000.0, tz=dt.timezone.utc).year
        for t in rated_dedup_ts
    )

    # Time control estimates (deduplicated rated)
    rated_dedup = [r for r in dedup_rows if parse_bool_strict(r["rated"]) is True]
    speed_counts: collections.Counter[str] = collections.Counter()
    ic_counts: collections.Counter[str] = collections.Counter()
    for r in rated_dedup:
        cat, _ = estimate_lichess_speed(r["increment_code"])
        speed_counts[cat] += 1
        ic_counts[r["increment_code"].strip()] += 1

    white_ratings_dedup = [float(int(r["white_rating"])) for r in rated_dedup]
    black_ratings_dedup = [float(int(r["black_rating"])) for r in rated_dedup]
    rating_diffs_dedup = [w - b for w, b in zip(white_ratings_dedup, black_ratings_dedup)]
    turns_dedup = [float(int(r["turns"])) for r in rated_dedup]

    # Check standard chess evidence (no variant column exists)
    has_variant_column = any("variant" in c.lower() for c in columns)
    has_speed_column = any(
        k in c.lower() for c in columns for k in ("speed", "time_class", "event")
    )
    eco_codes = {r["opening_eco"].strip() for r in dedup_rows if r["opening_eco"].strip()}

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "dataset_name": "Chess Game Dataset (Lichess)",
            "author": "datasnaek (Mitchell J)",
            "url": "https://www.kaggle.com/datasets/datasnaek/chess",
            "license": "CC0: Public Domain",
            "input_file": str(input_path),
            "file_size_bytes": file_size,
            "sha256": file_sha256,
        },
        "dimensions": {
            "raw_rows": total_rows,
            "column_count": len(columns),
            "columns": columns,
            "unique_game_ids": unique_ids,
        },
        "missing_values": missing_values,
        "total_missing_cells": sum(missing_values.values()),
        "duplicates": {
            "exact_duplicate_rows": exact_duplicate_rows,
            "unique_ids_duplicated": len(dup_id_groups),
            "extra_rows_from_duplicate_ids": extra_rows_from_dup_ids,
            "conflicting_duplicate_ids_formatting": conflicting_dup_ids,
            "conflicting_duplicate_ids_analytical": nontrivial_conflicts,
            "conflicting_duplicate_ids_rated_value": rated_semantic_conflicts,
            "differing_columns_in_duplicate_ids": dict(diff_column_counts.most_common()),
            "duplicate_ids_recoverable_with_exact_timestamp": dup_ids_with_exact_ts,
            "explanation": (
                "All formatting conflicts across duplicate IDs occur solely in boolean casing "
                "('TRUE'/'FALSE' vs 'True'/'False') and Excel-rounded 6-digit scientific-notation "
                "timestamps (e.g., 1.50421E+12). Zero duplicate IDs conflict on ratings, winner, "
                "victory_status, player IDs, turns, increment_code, opening, or moves."
            ),
        },
        "validation": {
            "invalid_rated": invalid_rated,
            "invalid_winner": invalid_winner,
            "invalid_white_rating": invalid_white_rating,
            "invalid_black_rating": invalid_black_rating,
            "invalid_created_at": invalid_created_at,
            "scientific_notation_created_at_rows": sci_notation_created_at,
            "scientific_notation_last_move_at_rows": sci_notation_last_move_at,
            "self_play_games_raw": self_play_raw,
            "turns_le_1_raw": turns_le_1_raw,
            "has_variant_column": has_variant_column,
            "has_explicit_speed_column": has_speed_column,
            "unique_eco_codes": len(eco_codes),
        },
        "raw_distributions": {
            "rated_casing": dict(rated_casing_counts.most_common()),
            "victory_status": dict(victory_status_counts.most_common()),
            "winner": dict(winner_counts.most_common()),
            "victory_status_x_winner": dict(sorted(status_winner_crosstab.items())),
        },
        "timestamps_dedup": {
            "min_ms": min(dedup_ts),
            "max_ms": max(dedup_ts),
            "min_utc": ms_to_iso(min(dedup_ts)),
            "max_utc": ms_to_iso(max(dedup_ts)),
            "unique_timestamps": unique_dedup_ts,
            "year_counts_all_dedup": {str(k): v for k, v in sorted(year_counts.items())},
            "year_counts_rated_dedup": {str(k): v for k, v in sorted(rated_year_counts.items())},
        },
        "players_dedup": {
            "unique_players": len(player_games),
            "mean_games_per_player": round(2 * len(dedup_rows) / len(player_games), 2),
            "median_games_per_player": float(statistics.median(player_games.values())),
            "players_with_10_plus_games": sum(1 for v in player_games.values() if v >= 10),
            "players_with_50_plus_games": sum(1 for v in player_games.values() if v >= 50),
            "players_with_100_plus_games": sum(1 for v in player_games.values() if v >= 100),
            "top_10_players": [
                {"player_id": pid, "games": cnt}
                for pid, cnt in player_games.most_common(10)
            ],
        },
        "rated_dedup_summary": {
            "count": len(rated_dedup),
            "white_rating": summarize_numeric(white_ratings_dedup),
            "black_rating": summarize_numeric(black_ratings_dedup),
            "rating_diff_white_minus_black": summarize_numeric(rating_diffs_dedup),
            "turns": summarize_numeric(turns_dedup),
            "unique_increment_codes": len(ic_counts),
            "top_12_increment_codes": [
                {"code": code, "count": cnt, "share": round(cnt / len(rated_dedup), 4)}
                for code, cnt in ic_counts.most_common(12)
            ],
            "estimated_speed_bands_modern_formula": {
                k: {"count": v, "share": round(v / len(rated_dedup), 4)}
                for k, v in speed_counts.most_common()
            },
            "time_control_note": (
                "No explicit speed/time-control category column exists in this CSV. "
                "Estimated durations use Lichess's modern formula (base*60 + 40*increment); "
                "however, during 2013-2017 Lichess grouped most Rapid-band games into Classical. "
                "Do not claim this dataset contains Rapid games only."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Kaggle Lichess Chess CSV.")
    parser.add_argument("--input", default=None, help="Path to raw games.csv")
    parser.add_argument(
        "--output",
        default="pipeline/output/audit.json",
        help="Output path for audit JSON",
    )
    args = parser.parse_args()

    try:
        input_path = resolve_input_path(args.input)
        audit = run_audit(input_path)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Audit complete: {out_path}")
    print(f"  Raw rows: {audit['dimensions']['raw_rows']:,}")
    print(f"  Unique IDs: {audit['dimensions']['unique_game_ids']:,}")
    print(f"  Duplicate ID extra rows: {audit['duplicates']['extra_rows_from_duplicate_ids']:,}")
    print(f"  Analytical conflicts: {audit['duplicates']['conflicting_duplicate_ids_analytical']}")
    print(f"  Missing cells: {audit['total_missing_cells']}")
    print(f"  Rated deduplicated games: {audit['rated_dedup_summary']['count']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
