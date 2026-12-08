import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from checker import is_correct

# math
assert is_correct("math", "So the total is 1,250 dollars.", "1250")
assert not is_correct("math", "The answer is 12.", "13")

# multiple choice
assert is_correct("multiple_choice", "B", "B")
assert is_correct("multiple_choice", "The answer is C.", "C")
assert not is_correct("multiple_choice", "A", "D")

# facts and easy
assert is_correct("fact", "It was Paris, of course.", "Paris")
assert is_correct("fact", "Big Apple", "New York", "Big Apple|NYC")
assert is_correct("easy", "15", "5") is False   # 15 is not 5
assert is_correct("easy", "5", "5")

print("All checker tests passed.")
