"""Harder questions about the LARGE evaluation document (Phase 25B).

The Phase 14 questions were all answered correctly, so they cannot tell two settings
apart. These need two facts together, a small calculation, or an honest "not found".
"""

from src.evaluation.dataset import LARGE_ANSWERABLE, LARGE_UNANSWERABLE

HARD_ANSWERABLE = [
    {"id": "H1", "question": "How many rupees more does the Blue Cloud Latte cost at the Harbor "
     "branch than at the Valparo branch?", "expected": [["40", "forty"]]},
    {"id": "H2", "question": "Counting all seats, inside and outside, how many seats does the "
     "Valparo branch have?", "expected": [["46", "forty-six", "forty six"]]},
    {"id": "H3", "question": "Which branch can I visit on a Sunday?", "expected": [["harbor"]]},
    {"id": "H4", "question": "Which branch lets me use the Wi-Fi for a longer time?",
     "expected": [["valparo"]]},
    {"id": "H5", "question": "Where do the coffee beans come from?", "expected": [["nilgiri"]]},
    {"id": "H6", "question": "After how many paid coffees is one free at the Harbor branch?",
     "expected": [["9", "nine"]]},
]

HARD_UNANSWERABLE = [
    {"id": "H7", "question": "Is there car parking at the Harbor branch?"},
    {"id": "H8", "question": "What does an espresso cost at the Valparo branch?"},
]

ANSWERABLE = LARGE_ANSWERABLE + HARD_ANSWERABLE
UNANSWERABLE = LARGE_UNANSWERABLE + HARD_UNANSWERABLE