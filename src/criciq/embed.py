"""Optional: add Gemini embeddings to the search index and measure whether they help.

Run: python -m criciq.embed   (needs GEMINI_API_KEY; about 2,100 short texts are sent to Google)
"""

import json
import sys

from . import retrieval
from .agent import gemini_embedder, has_key
from .config import EVAL_DIR, REPORT_DIR


def main():
    if not has_key():
        sys.exit("Add GEMINI_API_KEY to the .env file first.")
    questions = json.loads((EVAL_DIR / "retrieval_questions.json").read_text())
    index, embed = retrieval.load_index(), gemini_embedder()
    index.add_embeddings(embed)
    retrieval.save(index)
    known = dict(zip([q["question"] for q in questions], embed([q["question"] for q in questions]), strict=True))
    report = retrieval.evaluate(index, questions, embed=lambda texts: [known[t] for t in texts])
    (REPORT_DIR / "search_with_embeddings.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
