"""Self-agreement counts, checked on the Hasdeo re-check of 30 hand-check points.

Its reported numbers: 21 / 30 = 70.0% [52.1, 83.3], 17 / 18 = 94.4% [74.2, 99.0], unsure only first 7, only second 1,
both 4. The 30 answer pairs are rebuilt from its confusion table.
"""

from defmon.agreement import agreement
from defmon.estimators import wilson

F, N, U = "forest", "non-forest", "unsure"
# (first, second): count, from the re-check confusion table
TABLE = {(F, F): 15, (F, N): 1, (N, N): 2, (N, U): 1, (U, F): 6, (U, N): 1, (U, U): 4}
FIRST = [f for (f, s), n in TABLE.items() for _ in range(n)]
SECOND = [s for (f, s), n in TABLE.items() for _ in range(n)]


def test_hasdeo_recheck_counts():
    a = agreement(FIRST, SECOND)
    assert a == {
        "n": 30,
        "same": 21,
        "n_decided_both": 18,
        "same_decided": 17,
        "unsure_first_only": 7,
        "unsure_second_only": 1,
        "unsure_both": 4,
    }


def test_wilson_matches_hasdeo():
    lo, hi = wilson(21, 30)
    assert round(100 * lo, 1) == 52.1 and round(100 * hi, 1) == 83.3
    lo, hi = wilson(17, 18)
    assert round(100 * lo, 1) == 74.2 and round(100 * hi, 1) == 99.0


def test_no_point_decided_both_times():
    a = agreement([U, U, F], [F, N, U])
    assert a["same"] == 0 and a["n_decided_both"] == 0 and a["same_decided"] == 0
    assert (a["unsure_first_only"], a["unsure_second_only"], a["unsure_both"]) == (2, 1, 0)
