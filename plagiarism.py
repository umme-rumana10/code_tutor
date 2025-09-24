from difflib import SequenceMatcher
from typing import Any, Dict, List


def _similarity_ratio(a: str, b: str) -> float:
    return float(SequenceMatcher(None, a, b).ratio())


def analyze_plagiarism_against_history(
    current_code: str, history: List[Dict[str, Any]], threshold: float = 0.85
) -> Dict[str, Any]:
    """Compare current code against past submissions and return similarity metrics.

    Returns:
      {
        'max_similarity': float,
        'suspected': bool,
        'matches': [ { 'submission_id': int, 'similarity': float }, ... ]
      }
    """
    matches: List[Dict[str, Any]] = []
    for item in history:
        prev_code = str(item.get("code", ""))
        submission_id = item.get("id")
        sim = _similarity_ratio(current_code, prev_code)
        matches.append({"submission_id": submission_id, "similarity": sim})

    max_similarity = max((m["similarity"] for m in matches), default=0.0)
    suspected = bool(max_similarity >= threshold)
    # sort descending by similarity
    matches.sort(key=lambda m: m["similarity"], reverse=True)
    # return top 5 for brevity
    top_matches = matches[:5]

    return {
        "max_similarity": max_similarity,
        "suspected": suspected,
        "threshold": threshold,
        "matches": top_matches,
    }




