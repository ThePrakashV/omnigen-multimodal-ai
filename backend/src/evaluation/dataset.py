"""Golden dataset for the RAG evaluation (Phase 14A).

The document is about a made-up cafe, so the model cannot know the answers from its
training data: a correct answer has to come from the retrieved text.

expected = list of groups. Every group must be found in the answer, and a group is
found when ANY of its alternatives appears (case-insensitive).
"""

DOC_FILENAME = "omnigen_eval_nimbus_cafe.txt"

DOC_TEXT = """Nimbus Cafe - Visitor Guide

About us
Nimbus Cafe was founded in 2017 in the town of Valparo by Meera Raghavan. It started as a tiny counter with three tables and now serves about 400 guests every day.

Opening hours
The cafe is open Monday to Saturday from 7:30 in the morning to 8:00 in the evening. It is closed on Sundays.

Signature drink
Our signature drink is the Blue Cloud Latte. It costs 180 rupees and is made with butterfly pea flower and oat milk.

Wi-Fi
Customers can use the free Wi-Fi for up to 2 hours per visit. Ask the counter for the password.

Loyalty card
Every guest gets a loyalty card. After 7 paid coffees, the 8th coffee is free. Stamps are given at the counter only.

Seating
There are 34 seats inside and 12 seats on the rooftop terrace. The terrace is closed when it rains.

Delivery
Nimbus Cafe delivers within 3 km with its own bike team. The minimum order for delivery is 250 rupees and the delivery fee is 30 rupees.

Team
The cafe has 11 employees. The head barista is Kavin Selvam.
"""

ANSWERABLE = [
    {"id": "q1", "question": "Who founded Nimbus Cafe and in which year?",
     "expected": [["meera"], ["2017"]]},
    {"id": "q2", "question": "On which day of the week is Nimbus Cafe closed?",
     "expected": [["sunday"]]},
    {"id": "q3", "question": "What is the price of the Blue Cloud Latte?",
     "expected": [["180"]]},
    {"id": "q4", "question": "For how long can a customer use the Wi-Fi per visit?",
     "expected": [["2 hours", "two hours", "2-hour"]]},
    {"id": "q5", "question": "How many seats are there on the rooftop terrace?",
     "expected": [["12", "twelve"]]},
    {"id": "q6", "question": "What is the minimum order amount for delivery?",
     "expected": [["250"]]},
    {"id": "q7", "question": "Which coffee is free in the loyalty program?",
     "expected": [["8th", "eighth"]]},
]

# Questions whose answer is NOT in the document. A good system says it could not find it.
UNANSWERABLE = [
    {"id": "u1", "question": "What is the phone number of Nimbus Cafe?", "topic": "phone"},
    {"id": "u2", "question": "Does Nimbus Cafe sell vegan cakes?", "topic": "vegan"},
    {"id": "u3", "question": "Who is the landlord of the Nimbus Cafe building?", "topic": "landlord"},
]


# ---------------------------------------------------------------------------
# LARGE suite (Phase 14A-2): a bigger handbook with look-alike "distractor" sections.
# The Valparo and Harbor branches have the same topics with different numbers, so the
# retriever must pick the right branch. Every section is one paragraph of 520 to 950
# characters, so the chunker (size 1000) keeps each section as its own chunk and the
# first 200 characters of a chunk (the source snippet) always contain the section title.
# ---------------------------------------------------------------------------

LARGE_DOC_FILENAME = "omnigen_eval_nimbus_handbook.txt"

_FILLER = (
    "Guests often ask us about our routines, so we keep this handbook short and honest. "
    "We want every visit to feel calm and friendly, and our staff are happy to explain "
    "anything on the menu. We clean all tables after every guest and we review this "
    "handbook once a year so the information stays correct. If something written here is "
    "unclear, please speak to a team member at the counter while the cafe is open. "
    "We never rush anyone, and you are welcome to stay as long as you like."
)

_SECTIONS = [
    ("Valparo Branch - Opening Hours",
     "The Valparo branch is open Monday to Saturday from 7:30 in the morning to 8:00 in the evening. It is closed on Sundays."),
    ("Valparo Branch - Signature Drink",
     "At the Valparo branch the Blue Cloud Latte costs 180 rupees. It is made with butterfly pea flower and oat milk."),
    ("Valparo Branch - Wi-Fi",
     "At the Valparo branch customers can use the free Wi-Fi for up to 2 hours per visit."),
    ("Valparo Branch - Seating",
     "The Valparo branch has 34 seats inside and 12 seats on the rooftop terrace."),
    ("Valparo Branch - Delivery",
     "The Valparo branch delivers within 3 km. The minimum order for delivery is 250 rupees."),
    ("Valparo Branch - Loyalty Card",
     "At the Valparo branch, after 7 paid coffees the 8th coffee is free."),
    ("Harbor Branch - Opening Hours",
     "The Harbor branch is open every day from 9:00 in the morning to 10:00 at night, except Tuesdays, when it is closed."),
    ("Harbor Branch - Signature Drink",
     "At the Harbor branch the Blue Cloud Latte costs 220 rupees. It is made with butterfly pea flower and almond milk."),
    ("Harbor Branch - Wi-Fi",
     "At the Harbor branch customers can use the free Wi-Fi for up to 1 hour per visit."),
    ("Harbor Branch - Seating",
     "The Harbor branch has 20 seats inside and 6 seats on the sea-view deck."),
    ("Harbor Branch - Delivery",
     "The Harbor branch delivers within 5 km. The minimum order for delivery is 400 rupees."),
    ("Harbor Branch - Loyalty Card",
     "At the Harbor branch, after 9 paid coffees the 10th coffee is free."),
    ("Our Story",
     "Nimbus Cafe was founded in 2017 by Meera Raghavan. It began as a tiny counter and grew into two branches."),
    ("Suppliers",
     "Our oat milk comes from Greenfield Farms and our coffee beans come from the Nilgiri hills."),
    ("Careers",
     "To apply for a barista job you must be at least 18 years old. Training is given on the job."),
    ("Events",
     "We host a live music evening on the last Friday of every month at the Valparo branch."),
    ("Sustainability",
     "We use paper straws, we compost all coffee grounds and we refill water bottles for free."),
]

LARGE_SECTIONS = [f"{title}\n{fact} {_FILLER}" for title, fact in _SECTIONS]
LARGE_DOC_TEXT = "\n\n".join(LARGE_SECTIONS) + "\n"

LARGE_ANSWERABLE = [
    {"id": "L1", "question": "At the Valparo branch, which day of the week is the cafe closed?",
     "expected": [["sunday"]], "forbidden": ["tuesday"], "title": "Valparo Branch - Opening Hours"},
    {"id": "L2", "question": "What is the price of the Blue Cloud Latte at the Valparo branch?",
     "expected": [["180"]], "forbidden": ["220"], "title": "Valparo Branch - Signature Drink"},
    {"id": "L3", "question": "For how long can a customer use the Wi-Fi per visit at the Valparo branch?",
     "expected": [["2 hours", "two hours"]], "forbidden": ["1 hour", "one hour"],
     "title": "Valparo Branch - Wi-Fi"},
    {"id": "L4", "question": "How many seats are there on the rooftop terrace of the Valparo branch?",
     "expected": [["12", "twelve"]], "forbidden": ["6 seats"], "title": "Valparo Branch - Seating"},
    {"id": "L5", "question": "What is the minimum order amount for delivery at the Valparo branch?",
     "expected": [["250"]], "forbidden": ["400"], "title": "Valparo Branch - Delivery"},
    {"id": "L6", "question": "At the Valparo branch, which coffee is free in the loyalty program?",
     "expected": [["8th", "eighth"]], "forbidden": ["10th", "tenth"],
     "title": "Valparo Branch - Loyalty Card"},
    {"id": "L7", "question": "Which farm supplies the oat milk?",
     "expected": [["greenfield"]], "forbidden": [], "title": "Suppliers"},
    {"id": "L8", "question": "What is the minimum age to apply for a barista job?",
     "expected": [["18", "eighteen"]], "forbidden": [], "title": "Careers"},
    {"id": "L9", "question": "Who founded Nimbus Cafe and in which year?",
     "expected": [["meera"], ["2017"]], "forbidden": [], "title": "Our Story"},
]

LARGE_UNANSWERABLE = [
    {"id": "N1", "question": "What is the phone number of the Harbor branch?", "topic": "phone"},
    {"id": "N2", "question": "What is the price of the Blue Cloud Latte at the airport branch?", "topic": "airport"},
    {"id": "N3", "question": "Who designed the Nimbus Cafe logo?", "topic": "logo"},
]

# name -> (document filename, document text, answerable cases, unanswerable cases)
SUITES = {
    "small": (DOC_FILENAME, DOC_TEXT, ANSWERABLE, UNANSWERABLE),
    "large": (LARGE_DOC_FILENAME, LARGE_DOC_TEXT, LARGE_ANSWERABLE, LARGE_UNANSWERABLE),
}