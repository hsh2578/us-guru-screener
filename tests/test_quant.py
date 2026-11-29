import numpy as np
import pandas as pd

from metrics import COLUMNS
from quant import QUANT, rank


def _m(**rows):
    return pd.DataFrame([{**{c: np.nan for c in COLUMNS}, "universe": True, "is_fin": False, "is_util": False,
                          "mcap": 1e9, "op_pos2": True, **v} for v in rows.values()], index=pd.Index(list(rows), name="ticker"))


MAGIC = next(s for s in QUANT if s.id == "magic")


def test_magic_formula_ranks_sum_and_excludes_financials_utilities():
    m = _m(A=dict(ey_ev=0.2, roc_magic=0.5), B=dict(ey_ev=0.1, roc_magic=0.9), C=dict(ey_ev=0.3, roc_magic=0.1),
           F=dict(ey_ev=0.9, roc_magic=0.9, is_fin=True), U=dict(ey_ev=0.9, roc_magic=0.9, is_util=True),
           S=dict(ey_ev=0.9, roc_magic=0.9, mcap=4e8), N=dict(ey_ev=np.nan, roc_magic=0.9))
    res = rank(m, MAGIC)
    # 순위: ey C1 A2 B3, roc B1 A2 C3 → 합 A4 B4 C4 → 동률은 ey_ev 큰 쪽 먼저: C, A, B
    assert list(res["rows"].index) == ["C", "A", "B"] and list(res["rows"].score) == [4, 4, 4]
    assert [n for _, n in res["funnel"]] == [7, 6, 5, 4, 3, 3, 3, 3]


def test_top_30_cap():
    m = _m(**{f"T{i}": dict(ey_ev=0.01 * i, roc_magic=0.02 * i) for i in range(50)})
    res = rank(m, MAGIC)
    assert len(res["rows"]) == 30 and res["funnel"][-1] == ("상위 30", 30)
