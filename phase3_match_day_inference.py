"""
IPL Pre-Match Predictive Analytics Engine
Phase 3: Match-Day Inference Engine
====================================
Queries the PostgreSQL database to generate a pre-match prediction report
based on venue baselines, era-adjusted player stats, and head-to-head matchups.

Usage:
    python phase3_match_day_inference.py
"""

import os
from dotenv import load_dotenv
import psycopg2
import pandas as pd
import numpy as np

load_dotenv()
DB_URL = os.getenv('DATABASE_URL')
# --- DATABASE CONNECTION ---

if not DB_URL:
    raise ValueError("DATABASE_URL is missing. Please check your .env file.")

# --- MATCH DAY INPUTS ---
# Edit these to predict different matches! Make sure names match Cricsheet exactly.
MATCH_CONFIG = {
    "venue": "Wankhede Stadium",
    "batting_team_name": "Chennai Super Kings",
    "batting_xi": [
        "RD Gaikwad", "R Ravindra", "AM Rahane", "S Dube", 
        "DJ Mitchell", "RA Jadeja", "MS Dhoni", "DL Chahar", 
        "TU Deshpande", "M Pathirana", "Mustafizur Rahman"
    ],
    "bowling_team_name": "Mumbai Indians",
    "bowling_xi": [
        "RG Sharma", "Ishan Kishan", "SA Yadav", "NT Tilak Varma", 
        "HH Pandya", "TH David", "R Shepherd", "Mohammad Nabi", 
        "G Coetzee", "S Gopal", "JJ Bumrah"
    ]
}

# Average IPL baselines for multipliers
LEAGUE_AVG_SR = 135.0
LEAGUE_AVG_ECON = 8.5

def get_db_connection():
    return psycopg2.connect(DB_URL)

def generate_prediction(config):
    print(f"\n{'='*60}")
    print(f"🏏 MATCH INFERENCE: {config['batting_team_name']} vs {config['bowling_team_name']}")
    print(f"🏟️  VENUE: {config['venue']}")
    print(f"{'='*60}\n")

    conn = get_db_connection()

    try:
        # 1. VENUE BASELINE
        venue_query = "SELECT * FROM venue_stats WHERE venue = %s"
        toss_query = "SELECT * FROM venue_toss_edge WHERE venue = %s"
        
        v_stats = pd.read_sql(venue_query, conn, params=(config['venue'],))
        t_stats = pd.read_sql(toss_query, conn, params=(config['venue'],))

        if v_stats.empty:
            print(f"❌ Venue '{config['venue']}' not found in database.")
            return

        v_row = v_stats.iloc[0]
        # Use Impact Era score if available, otherwise historical
        base_score = v_row['avg_score_era'] if pd.notna(v_row['avg_score_era']) else v_row['avg_score']
        pace_dom = v_row['pace_dominant_era'] if pd.notna(v_row['pace_dominant_era']) else v_row['pace_dominant']
        pitch_type = "Pace-Dominant" if pace_dom else "Spin-Dominant"

        print(f"[VENUE ANALYSIS]")
        print(f"➤ Base Par Score (1st Innings): {base_score:.1f}")
        print(f"➤ Pitch Bias: {pitch_type}")
        
        if not t_stats.empty:
            t_row = t_stats.iloc[0]
            edge = t_row['toss_bat_edge']
            if edge > 0:
                print(f"➤ Toss Edge: Batting First is favoured by +{edge:.1f} runs")
            else:
                print(f"➤ Toss Edge: Chasing is favoured by {abs(edge):.1f} runs")

        # 2. BATTING FIREPOWER (Top 7 Batters)
        top_7_batters = config['batting_xi'][:7]
        bat_query = "SELECT player_name, strike_rate, strike_rate_era FROM player_stats_master WHERE player_name = ANY(%s) AND player_role = 'batter'"
        bat_stats = pd.read_sql(bat_query, conn, params=(top_7_batters,))

        if bat_stats.empty:
            print("\n❌ Could not find batting stats for the provided XI.")
            return

        # Calculate era-weighted Strike Rate for the lineup
        bat_stats['true_sr'] = np.where(bat_stats['strike_rate_era'].notna(), bat_stats['strike_rate_era'], bat_stats['strike_rate'])
        lineup_sr = bat_stats['true_sr'].mean()
        batting_multiplier = lineup_sr / LEAGUE_AVG_SR

        print(f"\n[{config['batting_team_name'].upper()} BATTING]")
        print(f"➤ Lineup True Strike Rate: {lineup_sr:.1f} (League Avg: {LEAGUE_AVG_SR})")
        print(f"➤ Batting Power Multiplier: {batting_multiplier:.3f}x")

        # 3. BOWLING RESTRICTION (Top 5 Bowlers from the Bowling XI)
        bowl_query = "SELECT player_name, economy, economy_era FROM player_stats_master WHERE player_name = ANY(%s) AND player_role = 'bowler'"
        bowl_stats = pd.read_sql(bowl_query, conn, params=(config['bowling_xi'],))

        # Sort by most balls bowled historically to get the main 5 bowlers, but for simplicity we average the top 5 lowest economies
        bowl_stats['true_econ'] = np.where(bowl_stats['economy_era'].notna(), bowl_stats['economy_era'], bowl_stats['economy'])
        if not bowl_stats.empty:
            main_bowlers = bowl_stats.sort_values('true_econ').head(5)
            lineup_econ = main_bowlers['true_econ'].mean()
            # Lower economy is better, so the multiplier scales down the expected score
            bowling_multiplier = lineup_econ / LEAGUE_AVG_ECON
        else:
            lineup_econ = LEAGUE_AVG_ECON
            bowling_multiplier = 1.0

        print(f"\n[{config['bowling_team_name'].upper()} BOWLING]")
        print(f"➤ Attack True Economy: {lineup_econ:.2f} (League Avg: {LEAGUE_AVG_ECON})")
        print(f"➤ Bowling Restriction Multiplier: {bowling_multiplier:.3f}x")

        # 4. PREDICTED SCORE CALCULATION
        projected_score = base_score * batting_multiplier * bowling_multiplier

        print(f"\n{'*'*60}")
        print(f"🎯 ALGORITHMIC PROJECTION: {projected_score - 4:.0f} - {projected_score + 4:.0f} Runs")
        print(f"{'*'*60}")

        # 5. KEY MATCHUPS (Head-to-Head)
        print(f"\n[🔥 KEY HEAD-TO-HEAD MATCHUPS (Min 10 balls)]")
        matchup_query = """
            SELECT batter, bowler, balls, runs, dismissals, strike_rate 
            FROM matchup_matrix 
            WHERE batter = ANY(%s) AND bowler = ANY(%s) AND balls >= 10
            ORDER BY strike_rate DESC
        """
        matchups = pd.read_sql(matchup_query, conn, params=(config['batting_xi'], config['bowling_xi']))
        
        if not matchups.empty:
            # Show top 3 fastest scoring matchups
            print("Batters Dominating:")
            for _, m in matchups.head(3).iterrows():
                print(f"  ⚡ {m['batter']} destroys {m['bowler']}: {m['runs']} runs in {m['balls']} balls (SR: {m['strike_rate']:.1f}, Outs: {m['dismissals']})")
            
            # Show top 3 most lethal bowlers
            print("\nBowlers Dominating:")
            bowler_dom = matchups[matchups['strike_rate'] < 110].sort_values('dismissals', ascending=False)
            for _, m in bowler_dom.head(3).iterrows():
                print(f"  🧱 {m['bowler']} locks down {m['batter']}: {m['runs']} runs in {m['balls']} balls (SR: {m['strike_rate']:.1f}, Outs: {m['dismissals']})")
        else:
            print("  No significant historical matchups found between these XIs.")
            
    finally:
        conn.close()

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore') # Suppress pandas SQLAlchemy warnings for cleaner output
    
    # Run the engine
    generate_prediction(MATCH_CONFIG)