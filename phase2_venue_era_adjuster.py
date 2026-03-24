"""
IPL Pre-Match Predictive Analytics Engine
Phase 2: Venue & Era Adjuster
==============================
Reads the same Cricsheet ball-by-ball data already parsed in Phase 1 and
produces two outputs:

  1. venue_stats       — 1st-innings average scores per venue, split by
                         all-time vs Impact Era (2023+), plus pitch bias.
  2. venue_toss_edge   — How much the toss decision (bat/field) shifts
                         expected score at each venue.

The venue_stats table feeds directly into the Phase 3 match-day feature
vector as the "Venue Average (Impact Era)" multiplier.

Usage:
    python phase2_venue_era_adjuster.py --data-dir ./cricsheet_ipl --db-url postgresql://postgres:pass@localhost:5432/ipl_analytics

    # CSV-only (no DB needed):
    python phase2_venue_era_adjuster.py --data-dir ./cricsheet_ipl --csv-only

Dependencies:
    pip install pandas psycopg2-binary tqdm
"""

import io
import json
import argparse
import logging
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import numpy as np
import psycopg2
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMPACT_ERA_START = 2023
MIN_MATCHES_VENUE = 5       # Minimum matches to include a venue in stats
MIN_MATCHES_ERA   = 3       # Lower threshold for era-specific stats


# ---------------------------------------------------------------------------
# Step 1 – Parse Cricsheet JSONs into match-level innings summaries
#           (lighter than Phase 1 — we only need innings totals + metadata)
# ---------------------------------------------------------------------------

def parse_match_summary(filepath: Path) -> list[dict]:
    """
    Extract one row per innings from a Cricsheet JSON.
    Returns match-level metadata + innings total runs and wickets.
    """
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})

    # Season normalisation (same logic as Phase 1)
    season = info.get("season", "unknown")
    try:
        raw = str(season)
        if "/" in raw:
            end_part = raw.split("/")[-1].strip()
            season_year = int("20" + end_part) if len(end_part) == 2 else int(end_part)
        else:
            season_year = int(raw)
    except ValueError:
        season_year = 0

    venue    = info.get("venue", "unknown")
    city     = info.get("city", "unknown")
    teams    = info.get("teams", [])
    toss     = info.get("toss", {})
    toss_winner   = toss.get("winner", "")
    toss_decision = toss.get("decision", "")   # "bat" or "field"
    match_type    = info.get("match_type", "")
    gender        = info.get("gender", "")
    is_night      = 1 if info.get("match_type_number") else 0  # proxy

    # Determine which team batted first
    if toss_decision == "bat":
        team_batting_first = toss_winner
    elif toss_decision == "field" and len(teams) == 2:
        team_batting_first = [t for t in teams if t != toss_winner][0]
    else:
        team_batting_first = ""

    rows = []
    for innings_idx, innings in enumerate(data.get("innings", []), start=1):
        batting_team = innings.get("team", "")
        deliveries_all = []
        for over_obj in innings.get("overs", []):
            for delivery in over_obj.get("deliveries", []):
                deliveries_all.append(delivery)

        if not deliveries_all:
            continue

        runs_total   = sum(d.get("runs", {}).get("total", 0) for d in deliveries_all)
        wickets_total = sum(1 for d in deliveries_all if d.get("wickets"))
        balls_legal  = sum(
            1 for d in deliveries_all
            if "wides" not in d.get("extras", {}) and "noballs" not in d.get("extras", {})
        )
        fours  = sum(1 for d in deliveries_all if d.get("runs", {}).get("batter") == 4)
        sixes  = sum(1 for d in deliveries_all if d.get("runs", {}).get("batter") == 6)

        # Phase run breakdowns
        phase_runs = {"powerplay": 0, "middle": 0, "death": 0}
        phase_wkts = {"powerplay": 0, "middle": 0, "death": 0}
        for over_obj in innings.get("overs", []):
            over_num = over_obj["over"] + 1
            phase = "powerplay" if over_num <= 6 else ("middle" if over_num <= 15 else "death")
            for delivery in over_obj.get("deliveries", []):
                phase_runs[phase] += delivery.get("runs", {}).get("total", 0)
                if delivery.get("wickets"):
                    phase_wkts[phase] += 1

        # Pace vs spin wickets (proxy: count deliveries per bowler type)
        # We need bowler names — use the same SPIN_KEYWORDS from Phase 1
        spin_wkts = 0
        pace_wkts = 0
        for d in deliveries_all:
            if d.get("wickets"):
                bowler = d.get("bowler", "").lower()
                is_spin = any(kw in bowler for kw in [
                    "chahal", "kuldeep", "ashwin", "jadeja", "mishra", "narine",
                    "tahir", "patel", "bishnoi", "chakravarthy", "sundar", "zampa",
                    "santner", "rashid", "imad", "axar", "pravin", "krishnamurthy",
                    "gopal", "shahbaz", "varun",
                ])
                if is_spin:
                    spin_wkts += 1
                else:
                    pace_wkts += 1

        rows.append({
            "match_id":           filepath.stem,
            "season":             season_year,
            "venue":              venue,
            "city":               city,
            "innings":            innings_idx,
            "batting_team":       batting_team,
            "team_batting_first": team_batting_first,
            "toss_winner":        toss_winner,
            "toss_decision":      toss_decision,
            "runs_total":         runs_total,
            "wickets":            wickets_total,
            "balls_legal":        balls_legal,
            "fours":              fours,
            "sixes":              sixes,
            "runs_pp":            phase_runs["powerplay"],
            "runs_mid":           phase_runs["middle"],
            "runs_death":         phase_runs["death"],
            "wkts_pp":            phase_wkts["powerplay"],
            "wkts_mid":           phase_wkts["middle"],
            "wkts_death":         phase_wkts["death"],
            "spin_wickets":       spin_wkts,
            "pace_wickets":       pace_wkts,
        })

    return rows


def load_all_summaries(data_dir: Path) -> pd.DataFrame:
    """Parse every Cricsheet JSON and return a match-innings DataFrame."""
    files = list(data_dir.glob("**/*.json"))
    log.info(f"Found {len(files)} JSON files in {data_dir}")

    all_rows: list[dict] = []
    for fp in tqdm(files, desc="Parsing match summaries"):
        try:
            rows = parse_match_summary(fp)
            all_rows.extend(rows)
        except Exception as e:
            log.warning(f"Skipped {fp.name}: {e}")

    df = pd.DataFrame(all_rows)
    log.info(f"Parsed {len(df):,} innings from {df['match_id'].nunique():,} matches")
    return df


# ---------------------------------------------------------------------------
# Step 2 – Compute venue stats
# ---------------------------------------------------------------------------

def compute_venue_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per (venue, innings) with:
    - All-time average score, wickets, boundary rate
    - Impact era (2023+) average score
    - Phase averages: PP / Middle / Death
    - Pitch bias: pace_dominant flag
    - Highest and lowest scores
    """
    # Only 1st innings for the "batting par" metric;
    # 2nd innings needed for toss edge — kept separate
    df1 = df[df["innings"] == 1].copy()

    def agg_venue(sub: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
        g = sub.groupby("venue").agg(
            **{
                f"matches{suffix}":        ("match_id", "nunique"),
                f"avg_score{suffix}":      ("runs_total", "mean"),
                f"avg_wickets{suffix}":    ("wickets", "mean"),
                f"highest_score{suffix}":  ("runs_total", "max"),
                f"lowest_score{suffix}":   ("runs_total", "min"),
                f"avg_fours{suffix}":      ("fours", "mean"),
                f"avg_sixes{suffix}":      ("sixes", "mean"),
                f"avg_pp_runs{suffix}":    ("runs_pp", "mean"),
                f"avg_mid_runs{suffix}":   ("runs_mid", "mean"),
                f"avg_death_runs{suffix}": ("runs_death", "mean"),
                f"total_spin_wkts{suffix}":("spin_wickets", "sum"),
                f"total_pace_wkts{suffix}":("pace_wickets", "sum"),
            }
        )
        g[f"avg_score{suffix}"]      = g[f"avg_score{suffix}"].round(2)
        g[f"avg_wickets{suffix}"]    = g[f"avg_wickets{suffix}"].round(2)
        g[f"avg_fours{suffix}"]      = g[f"avg_fours{suffix}"].round(2)
        g[f"avg_sixes{suffix}"]      = g[f"avg_sixes{suffix}"].round(2)
        g[f"avg_pp_runs{suffix}"]    = g[f"avg_pp_runs{suffix}"].round(2)
        g[f"avg_mid_runs{suffix}"]   = g[f"avg_mid_runs{suffix}"].round(2)
        g[f"avg_death_runs{suffix}"] = g[f"avg_death_runs{suffix}"].round(2)

        # Pace dominance: True if more wickets fell to pace than spin
        g[f"pace_dominant{suffix}"] = (
            g[f"total_pace_wkts{suffix}"] >= g[f"total_spin_wkts{suffix}"]
        )
        return g

    # All-time
    all_time = agg_venue(df1)

    # Impact era
    df1_era = df1[df1["season"] >= IMPACT_ERA_START]
    if not df1_era.empty:
        era = agg_venue(df1_era, suffix="_era")
        # Only keep venues with enough era matches
        era = era[era["matches_era"] >= MIN_MATCHES_ERA]
        all_time = all_time.join(
            era[["avg_score_era", "matches_era", "avg_pp_runs_era",
                 "avg_mid_runs_era", "avg_death_runs_era", "pace_dominant_era"]],
            how="left"
        )
    else:
        log.warning("No Impact era data found — era columns will be null.")

    # Filter to venues with enough overall matches
    all_time = all_time[all_time["matches"] >= MIN_MATCHES_VENUE].copy()
    all_time = all_time.reset_index()  # venue becomes a column

    # City lookup (most common city per venue)
    city_map = (
        df1.groupby("venue")["city"]
        .agg(lambda x: x.mode()[0] if len(x) > 0 else "")
    )
    all_time = all_time.join(city_map, on="venue")

    log.info(f"Venue stats computed for {len(all_time)} venues")
    return all_time


# ---------------------------------------------------------------------------
# Step 3 – Compute toss edge per venue
# ---------------------------------------------------------------------------

def compute_toss_edge(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each venue, compare average 1st-innings score when:
      - Toss winner chose to BAT
      - Toss winner chose to FIELD (i.e. opposition bats first)

    toss_bat_avg   = avg score when toss winner batted first
    toss_field_avg = avg score when toss winner fielded first (opposition batted)
    toss_bat_edge  = toss_bat_avg - toss_field_avg
                     Positive → batting first scores more → bat-first advantage
                     Negative → chasing favoured
    """
    df1 = df[df["innings"] == 1].copy()

    # Bat-first group: toss winner chose to bat
    bat_first = df1[df1["toss_decision"] == "bat"].groupby("venue").agg(
        toss_bat_matches=("match_id", "nunique"),
        toss_bat_avg=("runs_total", "mean"),
    ).round(2)

    # Field-first group: toss winner chose to field → other team bats
    field_first = df1[df1["toss_decision"] == "field"].groupby("venue").agg(
        toss_field_matches=("match_id", "nunique"),
        toss_field_avg=("runs_total", "mean"),
    ).round(2)

    toss = bat_first.join(field_first, how="outer")
    toss["toss_bat_edge"] = (toss["toss_bat_avg"] - toss["toss_field_avg"]).round(2)
    toss["chase_favoured"] = toss["toss_bat_edge"] < 0
    toss = toss.reset_index()

    log.info(f"Toss edge computed for {len(toss)} venues")
    return toss


# ---------------------------------------------------------------------------
# Step 4 – Season-by-season trend (useful for detecting venue changes)
# ---------------------------------------------------------------------------

def compute_venue_season_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-venue per-season 1st innings averages.
    Useful for spotting venues that changed dramatically (new pitches, etc.)
    """
    df1 = df[df["innings"] == 1].copy()

    trend = (
        df1.groupby(["venue", "season"])
        .agg(
            matches=("match_id", "nunique"),
            avg_score=("runs_total", "mean"),
            avg_pp=("runs_pp", "mean"),
            avg_death=("runs_death", "mean"),
        )
        .round(2)
        .reset_index()
    )
    trend = trend[trend["matches"] >= 2]  # at least 2 matches per season
    log.info(f"Season trend rows: {len(trend):,}")
    return trend


# ---------------------------------------------------------------------------
# Step 5 – Schema DDL
# ---------------------------------------------------------------------------

SCHEMA_DDL = """
DROP TABLE IF EXISTS venue_stats CASCADE;
DROP TABLE IF EXISTS venue_toss_edge CASCADE;
DROP TABLE IF EXISTS venue_season_trend CASCADE;

CREATE TABLE venue_stats (
    venue                TEXT NOT NULL,
    city                 TEXT,
    matches              INTEGER,
    avg_score            NUMERIC(6,2),
    avg_wickets          NUMERIC(4,2),
    highest_score        INTEGER,
    lowest_score         INTEGER,
    avg_fours            NUMERIC(5,2),
    avg_sixes            NUMERIC(5,2),
    avg_pp_runs          NUMERIC(5,2),
    avg_mid_runs         NUMERIC(5,2),
    avg_death_runs       NUMERIC(5,2),
    total_spin_wkts      INTEGER,     -- ADDED MISSING COLUMN
    total_pace_wkts      INTEGER,     -- ADDED MISSING COLUMN
    pace_dominant        BOOLEAN,
    -- Impact era columns
    matches_era          INTEGER,
    avg_score_era        NUMERIC(6,2),
    avg_pp_runs_era      NUMERIC(5,2),
    avg_mid_runs_era     NUMERIC(5,2),
    avg_death_runs_era   NUMERIC(5,2),
    pace_dominant_era    BOOLEAN,
    updated_at           TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (venue)
);

CREATE TABLE venue_toss_edge (
    venue                TEXT NOT NULL,
    toss_bat_matches     INTEGER,
    toss_bat_avg         NUMERIC(6,2),
    toss_field_matches   INTEGER,
    toss_field_avg       NUMERIC(6,2),
    toss_bat_edge        NUMERIC(6,2),
    chase_favoured       BOOLEAN,
    updated_at           TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (venue)
);

CREATE TABLE venue_season_trend (
    venue                TEXT NOT NULL,
    season               INTEGER NOT NULL,
    matches              INTEGER,
    avg_score            NUMERIC(6,2),
    avg_pp               NUMERIC(5,2),
    avg_death            NUMERIC(5,2),
    updated_at           TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (venue, season)
);
"""

# ---------------------------------------------------------------------------
# Step 6 – Storage (same COPY approach as Phase 1)
# ---------------------------------------------------------------------------

def _parse_db_url(db_url: str) -> dict:
    u = urlparse(db_url)
    return dict(
        host=u.hostname or "localhost",
        port=u.port or 5432,
        dbname=u.path.lstrip("/"),
        user=u.username,
        password=u.password,
    )


def _copy_df(conn, df: pd.DataFrame, table: str) -> None:
    """Stream DataFrame into PostgreSQL via COPY — no parameter limits."""
    # Convert whole-number floats to nullable integers
    for col in df.select_dtypes(include="float").columns:
        if (df[col].dropna() % 1 == 0).all():
            df[col] = df[col].astype("Int64")

    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)
    cols = ", ".join(df.columns)
    with conn.cursor() as cur:
        cur.copy_expert(
            f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '')",
            buf,
        )


def store_results(
    venue_stats: pd.DataFrame,
    toss_edge: pd.DataFrame,
    season_trend: pd.DataFrame,
    db_url: str,
    output_dir: Path,
    csv_only: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    vs_csv  = output_dir / "venue_stats.csv"
    te_csv  = output_dir / "venue_toss_edge.csv"
    vt_csv  = output_dir / "venue_season_trend.csv"

    venue_stats.to_csv(vs_csv,   index=False)
    toss_edge.to_csv(te_csv,     index=False)
    season_trend.to_csv(vt_csv,  index=False)
    log.info(f"CSVs saved → {output_dir}")

    if csv_only:
        log.info("--csv-only mode: skipping database load.")
        return

    connect_kwargs = _parse_db_url(db_url)
    try:
        conn = psycopg2.connect(**connect_kwargs)
    except psycopg2.OperationalError as e:
        log.error(f"DB connection failed: {e}")
        log.error(f"CSVs saved at {output_dir} — load manually with psql:")
        log.error(f"  \\copy venue_stats FROM '{vs_csv}' CSV HEADER")
        log.error(f"  \\copy venue_toss_edge FROM '{te_csv}' CSV HEADER")
        log.error(f"  \\copy venue_season_trend FROM '{vt_csv}' CSV HEADER")
        return

    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(SCHEMA_DDL)
            _copy_df(conn, venue_stats,   "venue_stats")
            _copy_df(conn, toss_edge,     "venue_toss_edge")
            _copy_df(conn, season_trend,  "venue_season_trend")
        log.info(f"Loaded {len(venue_stats):,} rows → venue_stats")
        log.info(f"Loaded {len(toss_edge):,} rows → venue_toss_edge")
        log.info(f"Loaded {len(season_trend):,} rows → venue_season_trend")
    except Exception as e:
        log.error(f"DB load failed: {e}")
        log.error(f"CSVs still saved at {output_dir}")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(data_dir: Path, db_url: str, output_dir: Path, csv_only: bool) -> None:
    log.info("=== Phase 2: Venue & Era Adjuster ===")

    # 1. Parse match summaries
    df = load_all_summaries(data_dir)
    if df.empty:
        log.error("No data parsed. Check --data-dir path.")
        return

    log.info(f"Seasons in dataset: {sorted(df['season'].unique())}")
    log.info(f"Unique venues: {df['venue'].nunique()}")

    # 2. Venue stats
    log.info("Computing venue stats...")
    venue_stats = compute_venue_stats(df)

    # Quick sanity print
    log.info("Top 5 venues by Impact Era avg score:")
    if "avg_score_era" in venue_stats.columns:
        top = (
            venue_stats[["venue", "avg_score_era", "matches_era"]]
            .dropna()
            .sort_values("avg_score_era", ascending=False)
            .head(5)
        )
        for _, row in top.iterrows():
            log.info(f"  {row['venue'][:40]:<40} {row['avg_score_era']:>6.1f} ({int(row['matches_era'])} matches)")

    # 3. Toss edge
    log.info("Computing toss edge...")
    toss_edge = compute_toss_edge(df)

    # 4. Season trend
    log.info("Computing season trend...")
    season_trend = compute_venue_season_trend(df)

    # 5. Store
    store_results(venue_stats, toss_edge, season_trend, db_url, output_dir, csv_only)

    log.info("=== Phase 2 complete. Next: phase3_match_day_inference.py ===")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IPL Phase 2 — Venue & Era Adjuster")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("./cricsheet_ipl"),
        help="Directory containing Cricsheet IPL JSON files",
    )
    parser.add_argument(
        "--db-url", type=str,
        default="postgresql://postgres:password@localhost:5432/ipl_analytics",
        help="PostgreSQL connection string",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./output"),
        help="Where to save CSVs",
    )
    parser.add_argument(
        "--csv-only", action="store_true",
        help="Skip DB load — just produce CSVs",
    )
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.db_url, args.output_dir, args.csv_only)
