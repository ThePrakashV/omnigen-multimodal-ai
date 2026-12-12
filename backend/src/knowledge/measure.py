"""Try the real extraction model on a few fixed sentences and time it.

Run from omnigen\\backend with Ollama running:  python -m src.knowledge.measure
It reads no database and no user data.
"""

import asyncio
import time

from src.core.exceptions import OmniGenError
from src.knowledge.extractor import FactExtractor

# (text, facts we hope to get as "subject predicate object")
CASES = (
    ("Naan Chennai la irukken.", {"user lives_in chennai"}),
    ("I work on OmniGen and I use FastAPI.", {"user works_on omnigen", "user uses fastapi"}),
    ("Prakash knows Python and Docker.", {"prakash has_skill python", "prakash has_skill docker"}),
    ("OmniGen uses PostgreSQL for storage.", {"omnigen uses postgresql"}),
    ("Kumar Coimbatore la work pannraan, Zoho company la.", {"kumar works_at zoho"}),
    ("Innaiku romba veyil.", set()),
)


async def main() -> None:
    extractor = FactExtractor()
    found_total = wanted_total = extra_total = 0
    for text, wanted in CASES:
        started = time.perf_counter()
        try:
            facts = await extractor.extract(text, allow_self=True)
        except OmniGenError as exc:
            print(f"STOPPED: {exc.message}")
            return
        seconds = time.perf_counter() - started
        got = {f"{f.subject} {f.predicate} {f.object}".casefold() for f in facts}
        found_total += len(got & wanted)
        wanted_total += len(wanted)
        extra_total += len(got - wanted)
        print(f"\n{text}  ({seconds:.1f} s)")
        for line in sorted(got) or ["(no facts)"]:
            print("   ", line)
    print(f"\nExact matches: {found_total}/{wanted_total}, other facts: {extra_total}")
    print("'Other' facts are not always wrong: read them yourself.")


if __name__ == "__main__":
    asyncio.run(main())