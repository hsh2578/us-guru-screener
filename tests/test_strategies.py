import numpy as np
import pandas as pd
import pytest

from metrics import COLUMNS
from quant import QUANT
from strategies import STRATEGIES, Cond as C, Strategy, by_id, evaluate

ALL = STRATEGIES + QUANT


def _m(**rows):
    """rows: ticker → {metric: value}. 나머지 지표는 결측, 유니버스 안."""
    return pd.DataFrame([{**{c: np.nan for c in COLUMNS}, "universe": True, **v} for v in rows.values()],
                        index=pd.Index(list(rows), name="ticker"))


def _s(*conds):
    return Strategy("t", "t", "guru", "", list(conds), [], kind="filter")


# ── 필터 엔진 (strategies.mask / evaluate) ──
def test_chip_operators_are_exact():
    res = evaluate(_m(A=dict(x=4.0), B=dict(x=3.9), C=dict(x=np.nan)), _s(C("x ≥ 4", "x", ">=", 4)))
    assert list(res["rows"].index) == ["A"]


def test_missing_metric_fails_and_shows_dash():
    res = evaluate(_m(A=dict(x=np.nan)), _s(C("x < 20", "x", "<", 20)))
    chk = res["checks"]["A"][0]
    assert res["rows"].empty and chk["pass"] is False and chk["value"] is None


def test_between_and_metric_comparison_and_flags():
    s = _s(C("0 < x < 1", "x", "between", (0, 1)), C("y > z", "y", ">", "z"), C("f", "f", "true"))
    m = _m(A=dict(x=0.5, y=2.0, z=1.0, f=True), Z=dict(x=0.0, y=2.0, z=1.0, f=True),
           Y=dict(x=0.5, y=1.0, z=1.0, f=True), F=dict(x=0.5, y=2.0, z=1.0, f=False))
    assert list(evaluate(m, s)["rows"].index) == ["A"]


def test_funnel_counts_follow_cond_order():
    m = _m(A=dict(x=1.0), B=dict(x=1.0), C=dict(x=0.0), D=dict(x=0.0), E=dict(x=1.0, universe=False))
    f = evaluate(m, _s(C("x > 0", "x", ">", 0)))["funnel"]
    assert f == [("공통 유니버스", 4), ("x > 0", 2)]


def test_fcf_check_shows_yahoo_source():
    res = evaluate(_m(A=dict(fcf=5.0, fcf_src="yahoo")), _s(C("FCF > 0", "fcf", ">", 0)))
    assert res["checks"]["A"][0]["basis"] == "출처: 야후"


def test_flag_conditions_fail_when_flag_is_missing():
    res = evaluate(_m(A=dict(is_fin=False), N=dict(is_fin=None)), _s(C("금융 제외", "is_fin", "false")))
    assert list(res["rows"].index) == ["A"]


# ── 전략 정의 ──
def test_seventeen_strategies_with_expected_ids():
    assert [s.id for s in ALL] == ["buffett", "munger", "lynch", "graham", "ackman", "oneil", "wood", "greenberg",
                                   "sacerdote", "welling", "fin_quality", "div_value", "div_high", "steady", "value_quality",
                                   "multifactor", "magic"]


def test_score_strategies_weights_sum_to_100_and_use_existing_columns():
    for s in STRATEGIES:
        assert s.kind == "score" and s.universe == "universe", s.id
        assert sum(f.weight for f in s.factors) == pytest.approx(100), s.id
        used = {f.metric for f in s.factors} | {c.metric for c in s.conds} | {c.metric for b in s.badges for c in b.conds}
        used |= {c.value for c in s.conds if isinstance(c.value, str)}
        assert used <= set(COLUMNS), (s.id, used - set(COLUMNS))
        assert "[설계값 · 백테스트 미검증]" in s.source, s.id
        assert len({f.metric for f in s.factors}) == len(s.factors), s.id   # 같은 지표 중복 없음


def test_principle_contradicting_conditions_absent():
    by = {s.id: s for s in ALL}
    assert not any(c.metric == "debt_ratio" and c.op in (">", ">=") for c in by["ackman"].conds)
    assert not any(c.metric in ("per", "per_now") and c.op in ("<", "<=") for c in by["munger"].conds)
    assert not any(c.metric == "pcr" for c in by["sacerdote"].conds)
    assert not any(c.metric in ("pbr", "pbr_now") for c in by["div_value"].conds)
    assert not any(c.metric == "roic" and c.op in ("<", "<=") for c in by["welling"].conds)
    assert not any(c.metric == "gross_margin" for c in by["sacerdote"].conds)


def test_graham_strict_badge_and_filters():
    g = by_id("graham")
    assert any(b.label.startswith("그레이엄 엄격") for b in g.badges)
    assert {"profit7", "nca_ltd", "current_ratio", "rev_ttm"} <= {c.metric for c in g.conds}


def test_lynch_pegy_badge():
    lynch = by_id("lynch")
    assert any(c.metric == "pegy" and c.op == "<=" and c.value == 0.5 for b in lynch.badges for c in b.conds)


def test_roic_based_strategies_exclude_financials():   # 은행은 예금이 부채라 ROIC·순부채/EBITDA 가 의미 없다
    for sid in ("buffett", "munger", "lynch", "graham", "ackman", "greenberg", "welling", "steady", "value_quality"):
        assert any(c.metric == "is_fin" and c.op == "false" for c in by_id(sid).conds), sid


def test_buffett_and_lynch_quality_gates():   # 원전 근거가 있는 자격 조건 (2026-11-29 사용자 요청으로 보강)
    b = {(c.metric, c.op, c.value) for c in by_id("buffett").conds}
    assert {("roic_med10", ">=", 0.15), ("roic_low_n10", "<=", 2), ("ltd_ni", "<=", 5), ("fcf", ">", 0)} <= b
    # 13F 대조(MCO·DVA 자본잠식은 자사주 매입 탓, KO·GOOGL ROE 최저는 일회성 해): ROE·자본 조건 대신 ROIC
    assert not {m for m, _, _ in b} & {"roe_min10", "roe_avg10", "equity_pos10"}
    assert ("debt_equity", "<=", 1 / 3) in {(c.metric, c.op, c.value) for c in by_id("lynch").conds}   # 자본 75 : 부채 25



GATES = {   # 통과 수 ≤ 60 을 위해 2026-11-29 보강한 원전·해외 구현 근거 조건 (전략 → 꼭 있어야 하는 조건)
    "buffett": {("ep", ">=", 0.04), ("eps_down_n10", "<=", 2)},
    "munger": {("roic_med10", ">=", 0.18), ("roic_low_n10", "<=", 1), ("rev_cagr10", ">=", 0.05), ("fcf_ev3", ">=", 0.03)},
    "lynch": {("pegy", "<=", 1.0)},
    "graham": {("ep3", ">=", 1 / 15)},
    "ackman": {("roic_med10", ">=", 0.15), ("fcf_ev", ">=", 0.04), ("loss_n10", "<=", 0), ("fcf_margin", ">=", 0.10)},
    "wood": {("rev_cagr3", ">=", 0.25)},
    "greenberg": {("er", ">=", 0.12)},
    "sacerdote": {("rev_growth", ">=", 0.20), ("rule40", ">=", 0.40)},
    "welling": {("opm_gap", ">", 0), ("ev_ebitda_rel", "<", 1), ("fcf_yield", ">=", 0.05)},
    "div_value": {("yield_pos10", ">=", 0.7)},
    "div_high": {("fcf_payout", "<=", 1.0), ("dps_cagr5", ">=", 0.03), ("payout", "<=", 0.8), ("mcap", ">=", 2e9)},
    "steady": {("rev_r2_10", ">=", 0.9), ("eps_r2_10", ">=", 0.8), ("rev_down_n10", "<=", 1)},
    "value_quality": {("roic", ">=", 0.15), ("op_margin_avg5", ">=", 0.10), ("per_now", "<=", 20),
                      ("pos_growth_ratio5", ">=", 0.8), ("rev_cagr5_fy", ">=", 0.07)},
}


def test_tightened_gates_present():
    for sid, need in GATES.items():
        have = {(c.metric, c.op, c.value) for c in by_id(sid).conds}
        assert need <= have, (sid, need - have)
    assert not any(c.metric == "rev_growth" and c.value == 0.10 for c in by_id("sacerdote").conds)
    assert not any(c.metric == "per_now" and c.value == 40 for c in by_id("value_quality").conds)


def test_multifactor_requires_all_blocks_top_quartile():
    mf = by_id("multifactor")
    assert mf.block_floor == 75 and {f.block for f in mf.factors} == {"Q", "V", "M"}



def test_tmt_includes_semicap_and_instruments():
    from metrics import SIC_SETS
    tmt = SIC_SETS["is_tmt"]
    assert any(lo <= 3559 <= hi for lo, hi in tmt) and any(lo <= 3827 <= hi for lo, hi in tmt)


def test_magic_formula_requires_two_years_operating_profit():   # ZVRA: 일회성 이익으로 갑자기 1위가 되는 것 방지
    magic = next(s for s in QUANT if s.id == "magic")
    assert ("op_pos2", "true") in {(c.metric, c.op) for c in magic.conds}


def test_theme_concentration_strategies_have_no_sector_cap():
    assert by_id("sacerdote").sector_cap is None and by_id("wood").sector_cap is None
    assert by_id("fin_quality").sector_cap is None   # 전부 금융(Money) 한 산업
    assert by_id("buffett").sector_cap == 0.3


def test_financial_quality_strategy():   # 은행·보험은 ROIC·FCF 대신 ROE·ROA·P/B
    f = by_id("fin_quality")
    have = {(c.metric, c.op, c.value) for c in f.conds}
    assert {("is_fin", "true", None), ("roe_avg10", ">=", 0.10), ("roa_avg10", ">=", 0.01), ("pbr_now", "<=", 2.5)} <= have
    assert f.group == "guru" and f.kind == "score"
