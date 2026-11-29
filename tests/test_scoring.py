import numpy as np
import pandas as pd
import pytest

from scoring import Badge, Factor, percentiles, score
from strategies import Cond as C, Strategy


def _m(n=4, **cols):
    d = {"universe": True, "sic": 3570, "mcap": 1e9, "accrual_flag": False, "x": np.arange(1, n + 1, dtype=float)}
    d.update(cols)
    return pd.DataFrame(d, index=[f"T{i}" for i in range(n)])


def _s(factors, conds=(), badges=()):
    return Strategy("t", "t", "guru", "", list(conds), [], factors=list(factors), badges=list(badges), kind="score",
                    universe="universe")


def test_percentile_direction():
    m = _m()
    assert percentiles(m, Factor("x", 1, "x")).tolist() == [25, 50, 75, 100]
    assert percentiles(m, Factor("x", 1, "x", higher_better=False)).tolist() == [100, 75, 50, 25]


def test_ties_get_average_rank():
    m = _m(x=[1.0, 1.0, 2.0, 3.0])
    assert percentiles(m, Factor("x", 1, "x")).tolist() == [37.5, 37.5, 75, 100]


def test_population_is_universe_not_passers():
    m = _m(flag=[True, True, True, False])
    res = score(m, _s([Factor("x", 1, "x")], conds=[C("f", "flag", "true")]))
    assert res["rows"].score.tolist() == [75.0, 50.0, 25.0]


def test_non_universe_rows_do_not_shift_percentiles():
    m = _m(universe=[True, True, True, False], x=[1.0, 2.0, 3.0, 100.0])
    assert percentiles(m, Factor("x", 1, "x"))[:3].round(2).tolist() == [33.33, 66.67, 100.0]


def test_sector_neutral_fallback():
    m = _m(7, sic=[3570] * 5 + [2000, 2000], x=[1, 2, 3, 4, 5, 10, 20.0])
    p = percentiles(m, Factor("x", 1, "x", sector_neutral=True))
    assert p["T4"] == 100 and p["T0"] == 20          # 같은 업종 5개 안에서
    assert p["T6"] == 100 and p["T5"] == pytest.approx(600 / 7)   # 2개 업종 → 유니버스 7개 기준


def test_missing_sic_is_its_own_group():
    m = _m(12, sic=[np.nan] * 12, x=np.arange(12.0))
    res = score(m, _s([Factor("x", 1, "x")]), top_n=10)
    assert len(res["rows"]) == 10   # 결측 SIC 가 한 업종으로 묶여 상한(3개)에 걸리지 않는다


def test_coverage_rule_and_partial_badge():
    m = _m(z=[np.nan, np.nan, 1.0, 2.0])
    res = score(m, _s([Factor("x", 80, "x"), Factor("z", 20, "z")]))
    assert res["n_insufficient"] == 0 and "부분 데이터" in res["rows"].loc["T0", "badges"]
    assert res["rows"].loc["T0", "score"] == 25.0
    res2 = score(m, _s([Factor("x", 60, "x"), Factor("z", 40, "z")]))
    assert res2["n_insufficient"] == 2 and res2["n_scored"] == 2 and res2["n_pass"] == 4


def test_sector_cap_nine_of_thirty():
    m = _m(40, sic=[3570] * 20 + list(range(4000, 6000, 100)), x=list(range(100, 120)) + list(range(20)))
    rows = score(m, _s([Factor("x", 1, "x")]))["rows"]
    assert len(rows) == 29 and (rows.sic == 3570).sum() == 9   # 3570 은 9개까지만 + 다른 업종 20개


def test_fewer_than_top_n_returns_all_with_rank():
    rows = score(_m(3), _s([Factor("x", 1, "x")]))["rows"]
    assert rows["rank"].tolist() == [1, 2, 3] and rows.index.tolist() == ["T2", "T1", "T0"]


def test_strategy_and_accrual_badges():
    m = _m(accrual_flag=[False, False, False, True])
    res = score(m, _s([Factor("x", 1, "x")], badges=[Badge("큰 값", [C("x≥3", "x", ">=", 3)])]))
    assert res["rows"].loc["T3", "badges"] == ["큰 값", "발생액 주의"] and res["rows"].loc["T0", "badges"] == []


def test_tie_breaks_by_market_cap():
    m = _m(x=[1.0, 1.0, 1.0, 1.0], mcap=[1.0, 3.0, 2.0, 4.0])
    assert score(m, _s([Factor("x", 1, "x")]))["rows"].index.tolist() == ["T3", "T1", "T2", "T0"]


def test_block_floor_keeps_only_all_blocks_in_top_third():   # 멀티팩터: 세 축 모두 상위 1/3
    m = _m(6, q=[6.0, 5, 4, 3, 2, 1], v=[6.0, 1, 5, 4, 3, 2])
    s = _s([Factor("q", 50, "q", block="Q"), Factor("v", 50, "v", block="V")])
    s.block_floor = 100 * 2 / 3
    res = score(m, s)
    assert res["rows"].index.tolist() == ["T0"] and res["n_pass"] == 1
    assert res["funnel"][-1] == ("모든 축 상위 1/3", 1)


def test_sector_cap_uses_broad_industry_when_present():   # 석유 생산(13)·정유(29)가 같은 에너지로 묶여야 한다
    m = _m(40, sic=[1311] * 10 + [2911] * 10 + list(range(4000, 6000, 100)), x=list(range(100, 120)) + list(range(20)),
           ind=["Enrgy"] * 20 + [f"I{k}" for k in range(20)])
    rows = score(m, _s([Factor("x", 1, "x")]))["rows"]
    assert (rows.ind == "Enrgy").sum() == 9


def test_sector_cap_can_be_disabled():   # 세서도트: TMT 집중이 전략 자체
    m = _m(40, sic=[3674] * 40, x=list(range(40)))
    s = _s([Factor("x", 1, "x")])
    s.sector_cap = None
    assert len(score(m, s)["rows"]) == 30
