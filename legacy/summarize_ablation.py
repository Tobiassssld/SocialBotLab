import json
from pathlib import Path


def load_result(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    result_dir = Path("results/ablation")


    baseline_path = result_dir / "baseline_seed42.json"
    baseline = load_result(baseline_path)
    baseline_ap = baseline["validation"]["bot_ap"]

    result_paths = sorted(
        path
        for path in result_dir.glob("*_seed42.json")
        if not path.name.startswith("smoke_")
    )

    for path in result_paths:
        result = load_result(path)

        bot_ap = result["validation"]["bot_ap"]
        features = result["features"]


        delta_ap = bot_ap - baseline_ap

        print(
            f"{path.stem:<45} "
            f"AP={bot_ap:.6f} "
            f"Delta={delta_ap:+.6f} "
            f"Features={len(features)}"
        )


if __name__ == "__main__":
    main()