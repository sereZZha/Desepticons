import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import statistics

from train_t3 import BASELINE, EVALUATION_LIMIT, SPEED, evaluate, rollout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=12500)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    weights = json.loads(Path(__file__).with_name("t3_weights.json").read_text())
    if weights["speed_mps"] != SPEED:
        raise ValueError("Скорость в весах не совпадает с конфигурацией проверки")

    with ProcessPoolExecutor(args.workers) as pool:
        episodes = list(pool.map(rollout, [
            (weights["weights"], args.seed + i, EVALUATION_LIMIT, True, True, (i % 5) * .002)
            for i in range(args.trials)
        ]))
    successful = [e for e in episodes if e["forward_m"] >= 3 and not e["fell"]]
    result = {
        "trials": args.trials,
        "successes": len(successful),
        "speed_mps": SPEED,
        "mean_seconds_to_3m": statistics.mean(e["seconds"] for e in successful) if successful else None,
        "baseline_example": evaluate(BASELINE, args.seed, 8, True),
        "episodes": episodes,
    }
    output = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    print(f'{len(successful)}/{args.trials}; среднее время: {result["mean_seconds_to_3m"]}')
    return 0 if len(successful) == args.trials else 1


if __name__ == "__main__":
    raise SystemExit(main())
