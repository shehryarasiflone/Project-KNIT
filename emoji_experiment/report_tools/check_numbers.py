"""List every decimal number in paper/main.tex's text that appears neither in a generated table nor in facts.json.
Whatever it prints has to be checked by hand (settings, derived differences, numbers from the knitting project).

    python report_tools/check_numbers.py      # from emoji_experiment/, after make_report.py and make_teaser.py"""
import json
import os
import re
from pathlib import Path

ROOT = Path(os.environ.get("EMOJI_ROOT", Path(__file__).resolve().parent.parent))
PAPER = Path(os.environ.get("EMOJI_PAPER", ROOT / "paper"))
tex = (PAPER / "main.tex").read_text()
body = tex.split(r"\begin{document}")[1]
body = re.sub(r"%.*", "", body)                                     # comments
known = set()
for t in (PAPER / "tables").glob("*.tex"):
    known |= set(re.findall(r"\d+\.\d+", t.read_text()))


def walk(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from walk(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from walk(y)
    elif isinstance(x, float):
        yield x


for x in walk(json.loads((PAPER / "facts.json").read_text())):
    for d in (1, 2, 3):
        known.add(f"{x:.{d}f}")
        known.add(f"{abs(x):.{d}f}")
nums = re.findall(r"(?<![\w.])(\d+\.\d+)", body)
missing = sorted({n for n in nums if n not in known}, key=float)
print(f"{len(set(nums))} distinct decimals in the text, {len(missing)} not in tables or facts.json:")
for n in missing:
    for m in list(re.finditer(re.escape(n), body))[:2]:
        c = m.start()
        print(f"  {n:>7}  ...{body[max(0, c - 70):c + 25].replace(chr(10), ' ')}...")
