import numpy as np
import pandas as pd

from check_13f import diagnose
from strategies import Cond as C, Strategy


def test_diagnose_reports_first_failing_condition_and_weight():
    m = pd.DataFrame({"universe": [True, True, False], "x": [5.0, 1.0, 9.0], "y": [1.0, 1.0, 1.0]}, index=["A", "B", "C"])
    s = Strategy("s", "s", "guru", "", [C("x ≥ 3", "x", ">=", 3), C("y ≥ 0", "y", ">=", 0)], [])
    h = pd.DataFrame({"ticker": ["A", "B", "C", None], "w": [0.5, 0.3, 0.15, 0.05]})
    out = diagnose(m, h, [s]).set_index("ticker")
    assert out.at["A", "result"] == "통과(s)" and out.at["B", "result"] == "x ≥ 3" and out.at["C", "result"] == "유니버스 밖"
    assert len(out) == 3   # 티커 매칭 실패 행은 뺀다


def test_diagnose_any_of_several_strategies_passes():   # 버핏 보유 금융주는 '금융 우량주' 전략에서 통과할 수 있다
    m = pd.DataFrame({"universe": [True], "x": [1.0], "f": [True]}, index=["A"])
    s1 = Strategy("a", "a", "guru", "", [C("x ≥ 3", "x", ">=", 3)], [])
    s2 = Strategy("b", "b", "guru", "", [C("금융", "f", "true")], [])
    out = diagnose(m, pd.DataFrame({"ticker": ["A"], "w": [1.0]}), [s1, s2])
    assert out.result.tolist() == ["통과(b)"]
    assert np.isclose(out.w.sum(), 1.0)
