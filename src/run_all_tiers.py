import argparse
import csv
import os

import pandas as pd

from checker import is_correct
from config import TIERS
from executor import ask

FIELDS = ["id", "tier", "model", "type", "correct", "latency", "tokens", "answer"]


def build_prompt(qtype, question):
    if qtype == "math":
        return (question + "\n\nSolve this step by step. "
                "End with the line: The answer is <number>")
    if qtype == "multiple_choice":
        return question + "\n\nAnswer with only the letter of the correct option."
    return question + "\n\nAnswer briefly in a few words."


def load_done(path):
    """Find which (id, tier) pairs are already finished, so we can resume."""
    if not os.path.exists(path):
        return set()
    done = pd.read_csv(path)
    return set(zip(done["id"], done["tier"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--limit", type=int, default=None,
                        help="only use the first N questions (for quick tests)")
    args = parser.parse_args()

    data = pd.read_csv(f"data/{args.split}.csv").fillna("")
    if args.limit:
        data = data.head(args.limit)

    out_path = f"data/results_{args.split}.csv"
    done = load_done(out_path)
    new_file = not os.path.exists(out_path)

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        for _, row in data.iterrows():
            prompt = build_prompt(row["type"], row["question"])
            for tier, model in TIERS.items():
                if (row["id"], tier) in done:
                    continue
                try:
                    result = ask(model, prompt)
                except Exception as error:
                    print(f"skip id={row['id']} tier={tier}: {error}")
                    continue
                correct = is_correct(row["type"], result["answer"],
                                     row["answer"], row["aliases"])
                writer.writerow({
                    "id": row["id"], "tier": tier, "model": model,
                    "type": row["type"], "correct": int(correct),
                    "latency": result["latency"], "tokens": result["tokens"],
                    "answer": result["answer"].replace("\n", " "),
                })
                f.flush()
            print(f"finished question {row['id']}")

    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
