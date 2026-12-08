import re
import string


def normalize(text):
    """Lowercase, remove punctuation and extra spaces."""
    text = str(text).lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def last_number(text):
    """Return the last number found in the text, or None."""
    text = str(text).replace(",", "")
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(numbers[-1]) if numbers else None


def pick_choice(text):
    """Find which option (A-E or 1-5) the answer picked, or None."""
    text = str(text).strip()
    m = re.search(r"answer\s*(?:is|:)?\s*\(?([A-E1-5])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\(?([A-E1-5])\b", text)
    if m:
        return m.group(1).upper()
    found = re.findall(r"\b([A-E1-5])\b", text)
    return found[-1].upper() if found else None


def contains_word(answer_norm, gold_norm):
    if not gold_norm:
        return False
    return re.search(r"\b" + re.escape(gold_norm) + r"\b", answer_norm) is not None


def is_correct(qtype, answer, gold, aliases=""):
    """Return True if the model's answer matches the known correct answer."""
    if qtype == "math":
        got = last_number(answer)
        try:
            return got is not None and abs(got - float(gold)) < 1e-6
        except ValueError:
            return False

    if qtype == "multiple_choice":
        return pick_choice(answer) == str(gold).strip().upper()

    # facts and easy questions: gold answer or any alias appears in the answer
    answer_norm = normalize(answer)
    options = [gold] + [a for a in str(aliases).split("|") if a]
    return any(contains_word(answer_norm, normalize(o)) for o in options)
