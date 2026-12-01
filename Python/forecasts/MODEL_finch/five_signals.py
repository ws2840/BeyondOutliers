"""Build the four member caches used by the Finch feature generator."""
import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from forecasts.MODEL_finch import fundamental, microstructure_features, microstructure_orderbook
from forecasts.MODEL_finch.price_path import path_features, path_validate
from forecasts.MODEL_finch.price_pressure import pressure_features, pressure_validate


def quote_scores(folder):
    points = folder / "points-and-depth.parquet"
    quotes = microstructure_features.build_points(include_diagnostics=False)
    quotes.to_parquet(points, index=False, compression="zstd")
    del quotes
    book = microstructure_orderbook.build_orderbook(points, pressure_only=True)
    book.to_parquet(folder / "orderbook.parquet", index=False, compression="zstd")


def fundamental_score(folder):
    scores = fundamental.monthly_scores()[["month", "ticker", "quality"]]
    scores.to_parquet(folder / "live_monthly.parquet", index=False, compression="zstd")


def pressure_score(folder):
    features = pressure_features.build_features()
    features.to_parquet(folder / "features.parquet", index=False, compression="zstd")
    del features
    pressure_validate.validate(folder)


def path_score(folder):
    path_features.generate(folder)
    path_validate.run(folder)


STAGES = {
    "quotes": ("microstructure", quote_scores),
    "fundamentals": ("fundamental", fundamental_score),
    "pressure": ("price_pressure", pressure_score),
    "path": ("price_path", path_score),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", *STAGES])
    parser.add_argument("--cache", "--scratch", type=Path, required=True,
                        help="Directory for intermediate member data and annual fits.")
    args = parser.parse_args()

    for name in STAGES if args.stage == "all" else [args.stage]:
        subfolder, build = STAGES[name]
        folder = args.cache.expanduser() / subfolder
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Building {name} in {folder}", flush=True)
        build(folder)
