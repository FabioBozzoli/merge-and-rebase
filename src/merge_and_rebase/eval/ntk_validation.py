"""Count-based checkpoint accuracy validation, avoiding float boundary errors."""
def top1_matches(actual: float, expected: float, n: int, allowed_predictions: int = 1) -> bool:
    if n <= 0:
        return False
    return abs(round(actual * n) - round(expected * n)) <= allowed_predictions
