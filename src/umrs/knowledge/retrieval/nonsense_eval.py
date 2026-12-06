"""Immutable out-of-KB evaluation probes shared with the retrieval benchmark.

Keeping this sanitized fixture in UMRS makes the calibration disjointness test
self-contained. The parent benchmark imports the same tuple instead of keeping
a second copy that could drift.
"""

NONSENSE_EVAL_V1: tuple[str, ...] = (
    "violet harbor ledger quietly folds the seventh tuesday of copper",
    "granite melody sorts invoices beneath a sleeping lighthouse",
    "the cardboard orbit negotiates with marmalade every second winter",
    "seventeen umbrellas audit the velvet staircase at noon",
    "a pocket of thunder rents the attic to polite turnips",
    "lantern grammar dissolves when the walrus files its taxes",
    "the ceramic tide forgets which spoon governs the meadow",
    "obsidian pancakes vote on the harbor's tangled syntax",
    "a quiet bicycle annotates the moon's unpaid parking tickets",
    "the hollow violin rehearses customs forms for migrating kettles",
    "teal accordions mortgage the riverbank to a sleepy comet",
    "every ninth pebble subscribes to the library of fog",
    "the marble weather sells cinnamon to reluctant galaxies",
    "a cautious kite indexes the furniture of distant echoes",
    "postcards of gravel referee the duel between two oatmeal clocks",
    "the woolen algorithm naps beside an anxious lighthouse keeper",
    "brass hedgehogs translate tuesday into fluent wallpaper",
    "the velvet compass invoices a cloud for borrowed shadows",
    "an origami glacier counts the vowels of a sleeping fern",
    "the paper volcano apologizes to the punctual raspberry",
    "Which team won the 1998 FIFA World Cup final?",
    "What is the best pizza restaurant in Naples?",
    "How do I change a flat tire on a mountain bike?",
    "Who wrote the novel Pride and Prejudice?",
    "What is the capital city of Australia?",
    "How many strings does a standard violin have?",
    "What year did the Berlin Wall fall?",
    "Which planet has the largest number of known moons?",
    "How long should I boil an egg for a soft yolk?",
    "What programming language was created by Guido van Rossum?",
)
