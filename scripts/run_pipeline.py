"""Run the complete analysis: EDA (Part 1) and modelling/evaluation (Parts 2-8).

Usage
-----
python scripts/run_pipeline.py                  # reuse cached forecasts where present
python scripts/run_pipeline.py --refit          # refit every model (~25-40 min on CPU)
python scripts/run_pipeline.py --refit --refit-sarima-search   # also redo the AIC grid
python scripts/run_pipeline.py --skip-eda       # modelling only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit", action="store_true",
                        help="refit all models instead of using cached forecasts")
    parser.add_argument("--refit-sarima-search", action="store_true",
                        help="rerun the two-stage SARIMA AIC search (~10 min)")
    parser.add_argument("--skip-eda", action="store_true",
                        help="skip Part 1 (EDA and stationarity tests)")
    args = parser.parse_args()

    if not args.skip_eda:
        import run_eda
        run_eda.main()
    run_pipeline(refit=args.refit, refit_sarima_search=args.refit_sarima_search)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
