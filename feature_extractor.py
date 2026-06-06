# ═══════════════════════════════════════════════════════════════
# feature_extractor.py
# Linguistic-Only Pipeline — Phase 3 is a pass-through.
# Acoustic features removed. Phase 2 CSV is copied directly
# to Phase 3 output so the pipeline structure stays intact.
# ═══════════════════════════════════════════════════════════════

import pandas as pd


def build_phase3_features(
    phase2_csv: str = "/content/processed/phase2_features.csv",
    output_csv: str = "/content/processed/phase3_features.csv"
) -> pd.DataFrame:
    """
    Linguistic-only pipeline: no acoustic features are extracted.
    Phase 2 output is passed through directly as Phase 3 output.
    """
    print("Loading Phase 2 data...")
    df = pd.read_csv(phase2_csv)
    print(f"  {len(df)} chunks loaded.")

    df.to_csv(output_csv, index=False)
    print(f"\n✅ Phase 3 complete (linguistic only — no acoustic extraction).")
    print(f"   {len(df.columns)} total columns. Saved to: {output_csv}")
    return df


if __name__ == "__main__":
    df = build_phase3_features()
    print(df.head())