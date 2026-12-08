import os
import pandas as pd
from datasets import load_dataset

SEED = 42
N_PER_SOURCE = 180  # questions taken from each public dataset

EASY = [
    ("What is the capital of France?", "Paris"),
    ("What is 2 + 3?", "5"),
    ("What color is the sky on a clear day?", "blue"),
    ("How many days are in a week?", "7"),
    ("What is the opposite of hot?", "cold"),
    ("What planet do we live on?", "Earth"),
    ("How many legs does a spider have?", "8"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is 10 minus 4?", "6"),
    ("What do bees make?", "honey"),
    ("How many months are in a year?", "12"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("What is frozen water called?", "ice"),
    ("What is the capital of India?", "New Delhi"),
    ("What is 3 times 3?", "9"),
    ("Which animal says meow?", "cat"),
    ("What gas do humans need to breathe?", "oxygen"),
    ("How many minutes are in an hour?", "60"),
    ("What is the first day of the week on most calendars?", "Sunday"),
    ("What is the chemical symbol for water?", "H2O"),
]


def get_gsm8k():
    ds = load_dataset("gsm8k", "main", split="test").shuffle(seed=SEED)
    rows = []
    for i in range(N_PER_SOURCE):
        item = ds[i]
        gold = item["answer"].split("####")[-1].strip().replace(",", "")
        rows.append({"source": "gsm8k", "type": "math",
                     "question": item["question"], "answer": gold, "aliases": ""})
    return rows


def get_arc():
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").shuffle(seed=SEED)
    rows = []
    for i in range(N_PER_SOURCE):
        item = ds[i]
        options = "\n".join(
            f"{label}) {text}"
            for label, text in zip(item["choices"]["label"], item["choices"]["text"])
        )
        question = item["question"] + "\n" + options
        rows.append({"source": "arc", "type": "multiple_choice",
                     "question": question, "answer": item["answerKey"], "aliases": ""})
    return rows


def get_trivia():
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation").shuffle(seed=SEED)
    rows = []
    for i in range(N_PER_SOURCE):
        item = ds[i]
        aliases = "|".join(item["answer"]["aliases"])
        rows.append({"source": "triviaqa", "type": "fact",
                     "question": item["question"], "answer": item["answer"]["value"],
                     "aliases": aliases})
    return rows


def get_easy():
    return [{"source": "easy", "type": "easy", "question": q, "answer": a, "aliases": ""}
            for q, a in EASY]


def main():
    all_rows = get_gsm8k() + get_arc() + get_trivia() + get_easy()
    df = pd.DataFrame(all_rows)

    train_parts, test_parts = [], []
    for source, group in df.groupby("source"):
        group = group.sample(frac=1, random_state=SEED)
        cut = int(len(group) * 2 / 3)
        train_parts.append(group.iloc[:cut])
        test_parts.append(group.iloc[cut:])

    train = pd.concat(train_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    test = pd.concat(test_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    train.insert(0, "id", range(len(train)))
    test.insert(0, "id", range(len(test)))

    os.makedirs("data", exist_ok=True)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    print(f"train: {len(train)} rows, test: {len(test)} rows")
    print("REMINDER: do not look at or tune on test.csv until the final evaluation.")


if __name__ == "__main__":
    main()
