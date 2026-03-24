"""
IPL Pre-Match Predictive Analytics Engine
Phase 1: Player-Level Aggregator
=================================
Parses Cricsheet ball-by-ball JSONs and produces a player_stats_master
table with career, phase-specific, and bowling-type-split metrics.

Usage:
    python phase1_player_aggregator.py --data-dir ./cricsheet_ipl --db-url postgresql://user:pass@localhost/ipl_analytics

Dependencies:
    pip install pandas psycopg2-binary sqlalchemy tqdm
"""

import io
import json
import argparse
import logging
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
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
# Over ranges (1-indexed, inclusive)
PHASE_MAP = {
    "powerplay": (1, 6),
    "middle":    (7, 15),
    "death":     (16, 20),
}

# Minimal lookup: known IPL spinners (expand as needed, or load from CSV)
# Keys are player name substrings (lowercase). Value is 'spin' or 'pace'.
# Any bowler not matched defaults to 'pace'.
SPIN_KEYWORDS = [
    "chahal", "kuldeep", "ashwin", "jadeja", "mishra", "narine",
    "tahir", "patel", "bishnoi", "chakravarthy", "sundar", "zampa",
    "santner", "rashid", "imad", "axar", "pravin", "krishnamurthy",
    "gopal", "shahbaz", "varun", "siraj",  # pace — intentionally absent
]

# Only include matches from this season onward for era-weighted stats
IMPACT_ERA_START = 2023


# ---------------------------------------------------------------------------
# Step 1 – Parse a single Cricsheet JSON into ball-level rows
# ---------------------------------------------------------------------------

def parse_match(filepath: Path) -> list[dict]:
    """Return a list of ball-level dicts from one Cricsheet IPL JSON."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})
    match_id = filepath.stem
    season = info.get("season", "unknown")
    venue = info.get("venue", "unknown")
    city = info.get("city", "unknown")

    # Normalise season to a 4-digit year.
    # Cricsheet uses two formats:
    #   "2023/24"  → take the end part "24" → prefix with "20" → 2024
    #   "2007/08"  → take the end part "08" → prefix with "20" → 2008
    #   "2009"     → already 4 digits → 2009
    try:
        raw = str(season)
        if "/" in raw:
            end_part = raw.split("/")[-1].strip()  # e.g. "24" or "08"
            if len(end_part) == 2:
                season_year = int("20" + end_part)
            else:
                season_year = int(end_part)
        else:
            season_year = int(raw)
    except ValueError:
        season_year = 0

    rows = []
    for innings_idx, innings in enumerate(data.get("innings", []), start=1):
        batting_team = innings.get("team", "")
        for over_obj in innings.get("overs", []):
            over_num = over_obj["over"] + 1  # Cricsheet uses 0-indexed overs
            for ball_num, delivery in enumerate(over_obj.get("deliveries", []), start=1):
                runs = delivery.get("runs", {})
                wickets = delivery.get("wickets", [])

                row = {
                    "match_id":        match_id,
                    "season":          season_year,
                    "venue":           venue,
                    "city":            city,
                    "innings":         innings_idx,
                    "batting_team":    batting_team,
                    "over":            over_num,
                    "ball":            ball_num,
                    "striker":         delivery.get("batter", ""),
                    "non_striker":     delivery.get("non_striker", ""),
                    "bowler":          delivery.get("bowler", ""),
                    "runs_batter":     runs.get("batter", 0),
                    "runs_extras":     runs.get("extras", 0),
                    "runs_total":      runs.get("total", 0),
                    "is_wicket":       1 if wickets else 0,
                    "wicket_kind":     wickets[0].get("kind", "") if wickets else "",
                    "is_wide":         1 if "wides" in delivery.get("extras", {}) else 0,
                    "is_noball":       1 if "noballs" in delivery.get("extras", {}) else 0,
                    "is_boundary_4":   1 if runs.get("batter") == 4 else 0,
                    "is_boundary_6":   1 if runs.get("batter") == 6 else 0,
                    "is_dot":          1 if runs.get("batter", 0) == 0 and not delivery.get("extras") else 0,
                }

                # Phase
                if over_num <= 6:
                    row["phase"] = "powerplay"
                elif over_num <= 15:
                    row["phase"] = "middle"
                else:
                    row["phase"] = "death"

                rows.append(row)

    return rows


def load_all_matches(data_dir: Path, ipl_only: bool = True) -> pd.DataFrame:
    """Parse every JSON in data_dir and concatenate into one DataFrame."""
    files = list(data_dir.glob("**/*.json"))
    log.info(f"Found {len(files)} JSON files in {data_dir}")

    all_rows: list[dict] = []
    for fp in tqdm(files, desc="Parsing matches"):
        try:
            rows = parse_match(fp)
            if rows:
                all_rows.extend(rows)
        except Exception as e:
            log.warning(f"Skipped {fp.name}: {e}")

    df = pd.DataFrame(all_rows)
    log.info(f"Total deliveries parsed: {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# Step 2 – Tag bowling type (pace / spin)
# ---------------------------------------------------------------------------

def tag_bowling_type(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'bowling_type' column: 'spin' or 'pace'."""
    def classify(name: str) -> str:
        name_lower = str(name).lower()
        for keyword in SPIN_KEYWORDS:
            if keyword in name_lower:
                return "spin"
        return "pace"

    df["bowling_type"] = df["bowler"].apply(classify)
    return df


# ---------------------------------------------------------------------------
# Step 3 – Compute batting metrics
# ---------------------------------------------------------------------------

def compute_batting_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per striker with:
    - Career: balls, runs, SR, avg, boundary %, dot %
    - Phase splits: SR in powerplay / middle / death
    - Bowling-type splits: SR vs pace / vs spin
    - Era-split: same metrics filtered to IMPACT_ERA_START+
    """
    # Legal deliveries for SR calculations (no wides)
    df_legal = df[df["is_wide"] == 0].copy()

    def agg_batting(sub: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
        g = sub.groupby("striker").agg(
            **{
                f"balls{suffix}":      ("is_wide", lambda x: (~x.astype(bool)).sum()),
                f"runs{suffix}":       ("runs_batter", "sum"),
                f"dismissals{suffix}": ("is_wicket", "sum"),
                f"fours{suffix}":      ("is_boundary_4", "sum"),
                f"sixes{suffix}":      ("is_boundary_6", "sum"),
                f"dots{suffix}":       ("is_dot", "sum"),
            }
        )
        # Avoid division by zero. Use where() + float cast so .round() never
        # sees pd.NA (which lacks __round__ in Python 3.13).
        balls = g[f"balls{suffix}"].astype(float)
        dism  = g[f"dismissals{suffix}"].astype(float)
        g[f"strike_rate{suffix}"]  = (g[f"runs{suffix}"] / balls.where(balls > 0) * 100).round(2)
        g[f"batting_avg{suffix}"]  = (g[f"runs{suffix}"] / dism.where(dism > 0)).round(2)
        g[f"boundary_pct{suffix}"] = (
            (g[f"fours{suffix}"] + g[f"sixes{suffix}"]) / balls.where(balls > 0) * 100
        ).round(2)
        g[f"dot_pct{suffix}"] = (g[f"dots{suffix}"] / balls.where(balls > 0) * 100).round(2)
        return g

    # --- Career (all seasons) ---
    career = agg_batting(df_legal)

    # --- Phase splits ---
    for phase, label in [("powerplay", "_pp"), ("middle", "_mid"), ("death", "_death")]:
        phase_df = df_legal[df_legal["phase"] == phase]
        phase_agg = (
            phase_df.groupby("striker")
            .agg(
                **{
                    f"balls{label}": ("is_wide", lambda x: (~x.astype(bool)).sum()),
                    f"runs{label}":  ("runs_batter", "sum"),
                }
            )
        )
        pb = phase_agg[f"balls{label}"].astype(float)
        phase_agg[f"strike_rate{label}"] = (
            phase_agg[f"runs{label}"] / pb.where(pb > 0) * 100
        ).round(2)
        career = career.join(phase_agg, how="left")

    # --- Bowling-type splits (vs pace / vs spin) ---
    for btype in ["pace", "spin"]:
        label = f"_vs_{btype}"
        sub = df_legal[df_legal["bowling_type"] == btype]
        btype_agg = (
            sub.groupby("striker")
            .agg(
                **{
                    f"balls{label}": ("is_wide", lambda x: (~x.astype(bool)).sum()),
                    f"runs{label}":  ("runs_batter", "sum"),
                }
            )
        )
        bb = btype_agg[f"balls{label}"].astype(float)
        btype_agg[f"strike_rate{label}"] = (
            btype_agg[f"runs{label}"] / bb.where(bb > 0) * 100
        ).round(2)
        career = career.join(btype_agg, how="left")

    # --- Impact era stats (2023+) ---
    df_era = df_legal[df_legal["season"] >= IMPACT_ERA_START]
    if not df_era.empty:
        era = agg_batting(df_era, suffix="_era")
        career = career.join(era, how="left")
    else:
        log.warning("No data found for Impact era (2023+). Era columns will be null.")

    career = career.reset_index().rename(columns={"striker": "player_name"})
    career["player_role"] = "batter"
    return career


# ---------------------------------------------------------------------------
# Step 4 – Compute bowling metrics
# ---------------------------------------------------------------------------

def compute_bowling_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per bowler with:
    - Career: balls bowled, runs conceded, wickets, economy, SR, avg
    - Phase splits: economy in powerplay / middle / death
    - Bowling type: pace / spin label
    """
    # Exclude wides/no-balls from bowling SR but include in economy
    df_legal   = df[df["is_wide"] == 0].copy()
    df_economy = df.copy()  # Extras count against economy

    def agg_bowling(sub_legal: pd.DataFrame, sub_economy: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
        g = sub_legal.groupby("bowler").agg(
            **{
                f"balls_bowled{suffix}": ("is_wide", lambda x: (~x.astype(bool)).sum()),
                f"wickets{suffix}":      ("is_wicket", "sum"),
            }
        )
        runs_conc = sub_economy.groupby("bowler")["runs_total"].sum().rename(f"runs_conceded{suffix}")
        g = g.join(runs_conc, how="left")

        overs = (g[f"balls_bowled{suffix}"] / 6).astype(float)
        wkts  = g[f"wickets{suffix}"].astype(float)
        balls = g[f"balls_bowled{suffix}"].astype(float)
        runs  = g[f"runs_conceded{suffix}"].astype(float)
        g[f"economy{suffix}"]    = (runs / overs.where(overs > 0)).round(2)
        g[f"bowling_sr{suffix}"] = (balls / wkts.where(wkts > 0)).round(2)
        g[f"bowling_avg{suffix}"]= (runs / wkts.where(wkts > 0)).round(2)
        g[f"wicket_pct{suffix}"] = (wkts / balls.where(balls > 0) * 100).round(2)
        return g

    # Career
    career = agg_bowling(df_legal, df_economy)

    # Phase splits (economy only)
    for phase, label in [("powerplay", "_pp"), ("middle", "_mid"), ("death", "_death")]:
        sub_e = df_economy[df_economy["phase"] == phase]
        sub_l = df_legal[df_legal["phase"] == phase]
        sub_agg = agg_bowling(sub_l, sub_e, suffix=label)
        career = career.join(sub_agg[[f"economy{label}", f"wicket_pct{label}"]], how="left")

    # Era split
    df_era_l = df_legal[df_legal["season"] >= IMPACT_ERA_START]
    df_era_e = df_economy[df_economy["season"] >= IMPACT_ERA_START]
    if not df_era_l.empty:
        era = agg_bowling(df_era_l, df_era_e, suffix="_era")
        career = career.join(era[[c for c in era.columns if "_era" in c]], how="left")

    # Attach bowling type
    btype_series = (
        df_legal.groupby("bowler")["bowling_type"]
        .agg(lambda x: x.mode()[0] if not x.empty else "pace")
    )
    career = career.join(btype_series, how="left")

    career = career.reset_index().rename(columns={"bowler": "player_name"})
    career["player_role"] = "bowler"
    return career


# ---------------------------------------------------------------------------
# Step 5 – Build batter × bowler matchup matrix
# ---------------------------------------------------------------------------

def compute_matchup_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Head-to-head: for every (striker, bowler) pair with ≥ 6 balls faced,
    compute balls, runs, SR, dismissals.
    Minimum ball threshold avoids noise from tiny samples.
    """
    df_legal = df[df["is_wide"] == 0].copy()

    matchup = (
        df_legal.groupby(["striker", "bowler"])
        .agg(
            balls=("is_wide", lambda x: (~x.astype(bool)).sum()),
            runs=("runs_batter", "sum"),
            dismissals=("is_wicket", "sum"),
            fours=("is_boundary_4", "sum"),
            sixes=("is_boundary_6", "sum"),
        )
        .reset_index()
    )

    MIN_BALLS = 6
    matchup = matchup[matchup["balls"] >= MIN_BALLS].copy()

    matchup["strike_rate"] = (matchup["runs"] / matchup["balls"] * 100).round(2)
    matchup["boundary_pct"] = (
        (matchup["fours"] + matchup["sixes"]) / matchup["balls"] * 100
    ).round(2)
    matchup["batter_dominance"] = (matchup["strike_rate"] / 100).round(3)  # 0-1 normalised

    matchup = matchup.rename(columns={"striker": "batter", "bowler": "bowler"})
    return matchup


# ---------------------------------------------------------------------------
# Step 6 – Store to PostgreSQL
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Step 6 – Store to PostgreSQL via psycopg2 COPY (no SQLAlchemy parameter limits)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Step 6 – Store to PostgreSQL via psycopg2 COPY
# ---------------------------------------------------------------------------

SCHEMA_DDL = """
DROP TABLE IF EXISTS player_stats_master CASCADE;
DROP TABLE IF EXISTS matchup_matrix CASCADE;

CREATE TABLE player_stats_master (
    player_name          TEXT NOT NULL,
    player_role          TEXT NOT NULL,
    
    -- Career Batting
    balls INTEGER, runs INTEGER, dismissals INTEGER,
    fours INTEGER, sixes INTEGER, dots INTEGER,
    strike_rate NUMERIC(6,2), batting_avg NUMERIC(6,2),
    boundary_pct NUMERIC(5,2), dot_pct NUMERIC(5,2),
    
    -- Phase Batting
    balls_pp INTEGER, runs_pp INTEGER, strike_rate_pp NUMERIC(6,2),
    balls_mid INTEGER, runs_mid INTEGER, strike_rate_mid NUMERIC(6,2),
    balls_death INTEGER, runs_death INTEGER, strike_rate_death NUMERIC(6,2),
    
    -- Type Batting
    balls_vs_pace INTEGER, runs_vs_pace INTEGER, strike_rate_vs_pace NUMERIC(6,2),
    balls_vs_spin INTEGER, runs_vs_spin INTEGER, strike_rate_vs_spin NUMERIC(6,2),
    
    -- Era Batting
    balls_era INTEGER, runs_era INTEGER, dismissals_era INTEGER,
    fours_era INTEGER, sixes_era INTEGER, dots_era INTEGER,
    strike_rate_era NUMERIC(6,2), batting_avg_era NUMERIC(6,2),
    boundary_pct_era NUMERIC(5,2), dot_pct_era NUMERIC(5,2),

    -- Career Bowling
    balls_bowled INTEGER, wickets INTEGER, runs_conceded INTEGER,
    economy NUMERIC(5,2), bowling_sr NUMERIC(6,2), bowling_avg NUMERIC(6,2),
    wicket_pct NUMERIC(5,2),
    
    -- Phase Bowling
    economy_pp NUMERIC(5,2), wicket_pct_pp NUMERIC(5,2),
    economy_mid NUMERIC(5,2), wicket_pct_mid NUMERIC(5,2),
    economy_death NUMERIC(5,2), wicket_pct_death NUMERIC(5,2),
    
    -- Era Bowling
    balls_bowled_era INTEGER, wickets_era INTEGER, runs_conceded_era INTEGER,
    economy_era NUMERIC(5,2), bowling_sr_era NUMERIC(6,2), bowling_avg_era NUMERIC(6,2),
    wicket_pct_era NUMERIC(5,2),
    
    bowling_type TEXT,
    updated_at TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (player_name, player_role)
);

CREATE TABLE matchup_matrix (
    batter TEXT NOT NULL, bowler TEXT NOT NULL,
    balls INTEGER, runs INTEGER, dismissals INTEGER,
    fours INTEGER, sixes INTEGER,
    strike_rate NUMERIC(6,2), boundary_pct NUMERIC(5,2),
    batter_dominance NUMERIC(5,3),
    updated_at TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (batter, bowler)
);
"""

def _parse_db_url(db_url: str) -> dict:
    """Convert postgresql://user:pass@host:port/db → psycopg2 connect kwargs."""
    u = urlparse(db_url)
    return dict(
        host=u.hostname or "localhost",
        port=u.port or 5432,
        dbname=u.path.lstrip("/"),
        user=u.username,
        password=u.password,
    )

def _copy_df(conn, df: pd.DataFrame, table: str) -> None:
    """
    Load a DataFrame into PostgreSQL using COPY FROM STDIN.
    This bypasses all parameter limits and fixes Pandas float formatting.
    """
    # --- NEW FIX: Convert .0 floats back to pure integers for Postgres ---
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            # If every non-null value in the column is a whole number (e.g. 193.0)
            if (df[col].dropna() % 1 == 0).all():
                df[col] = df[col].astype("Int64")  # Casts to Pandas nullable integer
    # ---------------------------------------------------------------------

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
    player_stats: pd.DataFrame,
    matchup: pd.DataFrame,
    db_url: str,
    output_dir: Path,
    csv_only: bool = False,
) -> None:
    """Save CSVs always; optionally load into PostgreSQL."""
    output_dir.mkdir(parents=True, exist_ok=True)

    psm_csv  = output_dir / "player_stats_master.csv"
    mmx_csv  = output_dir / "matchup_matrix.csv"

    player_stats.to_csv(psm_csv, index=False)
    matchup.to_csv(mmx_csv, index=False)
    log.info(f"CSVs saved → {output_dir}")

    if csv_only:
        log.info("--csv-only mode: skipping database load.")
        log.info(f"To load later:  python load_csv.py --db-url <url>")
        return

    # --- PostgreSQL load via COPY ---
    connect_kwargs = _parse_db_url(db_url)
    try:
        conn = psycopg2.connect(**connect_kwargs)
    except psycopg2.OperationalError as e:
        log.error(f"DB connection failed: {e}")
        log.error("CSVs are saved. Fix the DB connection and re-run with --csv-only=false")
        return

    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(SCHEMA_DDL)
                cur.execute("TRUNCATE TABLE player_stats_master")
                cur.execute("TRUNCATE TABLE matchup_matrix")
            _copy_df(conn, player_stats, "player_stats_master")
            _copy_df(conn, matchup, "matchup_matrix")
        log.info(f"Loaded {len(player_stats):,} rows → player_stats_master")
        log.info(f"Loaded {len(matchup):,} rows → matchup_matrix")
    except Exception as e:
        log.error(f"DB load failed: {e}")
        log.error(f"CSVs still saved at {output_dir} — load manually with psql:")
        log.error(f"  \\copy player_stats_master FROM '{psm_csv}' CSV HEADER")
        log.error(f"  \\copy matchup_matrix FROM '{mmx_csv}' CSV HEADER")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(data_dir: Path, db_url: str, output_dir: Path, csv_only: bool) -> None:
    log.info("=== Phase 1: Player-Level Aggregator ===")

    # 1. Parse
    df = load_all_matches(data_dir)
    if df.empty:
        log.error("No data parsed. Check --data-dir path.")
        return

    # 2. Tag bowling type
    df = tag_bowling_type(df)
    log.info(f"Seasons in dataset: {sorted(df['season'].unique())}")

    # 3. Batting stats
    log.info("Computing batting stats...")
    batting = compute_batting_stats(df)
    log.info(f"  → {len(batting):,} batters")

    # 4. Bowling stats
    log.info("Computing bowling stats...")
    bowling = compute_bowling_stats(df)
    log.info(f"  → {len(bowling):,} bowlers")

    # 5. Combine
    player_stats = pd.concat([batting, bowling], ignore_index=True)

    # 6. Matchup matrix
    log.info("Building matchup matrix...")
    matchup = compute_matchup_matrix(df)
    log.info(f"  → {len(matchup):,} matchup pairs (min 6 balls)")

    # 7. Store
    store_results(player_stats, matchup, db_url, output_dir, csv_only)

    log.info("=== Phase 1 complete. ===")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IPL Phase 1 — Player Aggregator")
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
        help="Where to save CSVs (always written regardless of DB status)",
    )
    parser.add_argument(
        "--csv-only", action="store_true",
        help="Skip DB load entirely — just produce CSVs",
    )
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.db_url, args.output_dir, args.csv_only)