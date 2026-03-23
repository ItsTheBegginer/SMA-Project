"""
Rule-based Virality Score calculator.
No ML — pure text signal heuristics.
"""

import re


def compute_virality(text: str) -> dict:
    """
    Returns:
        {
            "score":    float  [0, 1],
            "category": str    "Low" | "Medium" | "High"
        }
    """
    words = text.split()

    length_score   = min(len(text) / 280, 1.0) * 0.40   # weight 40 %
    exclaim_score  = text.count("!") * 0.05              # each ! adds 5 %
    caps_score     = sum(1 for w in words if w.isupper() and len(w) > 1) * 0.03
    hashtag_score  = text.count("#") * 0.04
    question_score = text.count("?") * 0.02
    num_score      = len(re.findall(r"\d+%", text)) * 0.03  # "90% of …"

    raw = length_score + exclaim_score + caps_score + hashtag_score + question_score + num_score
    score = round(min(raw, 1.0), 4)

    if score < 0.3:
        category = "Low"
    elif score < 0.7:
        category = "Medium"
    else:
        category = "High"

    return {"score": score, "category": category}
