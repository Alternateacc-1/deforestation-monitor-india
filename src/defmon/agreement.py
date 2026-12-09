"""Labeller self-agreement: two answers per point (forest / non-forest / unsure), compared unweighted."""

import pandas as pd

CLASSES = ["forest", "non-forest", "unsure"]


def agreement(first, second) -> dict[str, int]:
    """Counts for the report from two answer lists in the same point order."""
    first, second = pd.Series(list(first)), pd.Series(list(second))
    decided = first.isin(CLASSES[:2]) & second.isin(CLASSES[:2])
    return {
        "n": len(first),
        "same": int((first == second).sum()),  # unsure counts as a class here
        "n_decided_both": int(decided.sum()),
        "same_decided": int((decided & (first == second)).sum()),
        "unsure_first_only": int(((first == "unsure") & (second != "unsure")).sum()),
        "unsure_second_only": int(((first != "unsure") & (second == "unsure")).sum()),
        "unsure_both": int(((first == "unsure") & (second == "unsure")).sum()),
    }
