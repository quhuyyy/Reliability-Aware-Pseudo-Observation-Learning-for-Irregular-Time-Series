"""Run the non-deep imputation / classification baselines on the fix9 reporting mask.

    python3 scripts/run_baselines.py fix9mask --out results/baselines_fix9mask
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rapo_its.baselines import main  # noqa: E402

if __name__ == "__main__":
    main()
