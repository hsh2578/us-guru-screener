import numpy as np
import pandas as pd
import pytest

from collect import INSTANT_TAGS
from fundamentals import DURATION_TAGS
from metrics import COLUMNS, build

TODAY = pd.Timestamp("2026-11-15")
ENDS = pd.date_range("2024-12-31", periods=8, freq="QE")   # 2024Q4 … 2026Q3


def _q(cik=1, **cols):
    d = pd.DataFrame({"cik": cik, "end": ENDS, **{m: np.nan for m in DURATION_TAGS}})
    for k, v in cols.items():
        d[k] = v
    return d


def _b(cik=1, **cols):
    d = pd.DataFrame({"cik": cik, "end": ENDS[[3, 7]], **{m: np.nan for m in INSTANT_TAGS}})
    for k, v in cols.items():
        d[k] = v
    return d


def _run(qs, bs, sics=None, close=8.0, shares=100.0, dv=5e6, ann=None):
    q, b = pd.concat(qs, ignore_index=True), pd.concat(bs, ignore_index=True)
    ciks = sorted(q.cik.unique())
    comp = pd.DataFrame({"cik": ciks, "ticker": [f"T{c}" for c in ciks], "name": "x", "exchange": "NYSE",
                         "sic": pd.array([(sics or {}).get(c, 3711) for c in ciks], dtype="Int64"), "sic_desc": ""})
    px = pd.DataFrame({"close": close, "chg_1d": 0.0, "dollar_volume_20d": dv, "high52_ratio": 0.9, "ret_12_1": 0.1,
                       "pos_52w": -0.1, "ret_6m": 0.05, "k_ratio": 1.0}, index=pd.Index([f"T{c}" for c in ciks], name="ticker"))
    px["div_ttm"] = 0.0
    div = pd.DataFrame({"div_yield_5y": np.nan, "div_growth_years": 0, "div_spike": False}, index=px.index)
    ann = ann if ann is not None else pd.DataFrame(columns=["cik", "fy_end", "revenue", "op_income", "net_income", "eps_dil"])
    return build(q, b, ann, px, div, comp, pd.Series(shares, index=ciks), TODAY)


BASE_Q = dict(revenue=100.0, op_income=25.0, net_income=10.0, da=5.0, ocf=20.0, capex=4.0, eps_dil=0.1)
BASE_B = dict(equity=400.0, equity_total=400.0, liab_eq=1000.0, assets=1000.0, assets_cur=300.0, liab_cur=150.0,
              lt_debt=150.0, st_debt=50.0, cash=50.0)


def test_core_ratios_follow_spec_definitions():
    m = _run([_q(**BASE_Q)], [_b(**BASE_B)]).loc["T1"]
    assert m.ni_ttm == 40 and m.mcap == 800
    assert m.per == 20 and m.pbr == 2 and m.roe == pytest.approx(0.1)
    assert m.roic == pytest.approx(100 * 0.79 / (400 + 200 - 50))   # 세후 EBIT / (자본 + 이자부채 − 현금)
    assert m.current_ratio == 2.0 and m.liab == 600 and m.debt_ratio == pytest.approx(0.2) and m.liab_ratio == pytest.approx(1.5) and m.current_ratio_pct == 200
    assert m.debt == 200 and m.lt_debt_ratio == pytest.approx(450 / 1000)   # 비유동부채 / 총자산
    assert m.fcf == 64 and m.fcf_yield == pytest.approx(64 / 800)
    assert m.ev == pytest.approx(800 + 200 - 50) and m.ev_ebitda == pytest.approx(950 / 120)
    assert m.net_current_assets == 150 and m.psr == 2 and m.inv_sales == 0
    assert set(COLUMNS) <= set(_run([_q(**BASE_Q)], [_b(**BASE_B)]).reset_index().columns)


def test_negative_equity_gives_negative_pbr_but_missing_other_equity_ratios():   # 자본잠식: PBR 은 음수 그대로
    m = _run([_q(**BASE_Q)], [_b(**{**BASE_B, "equity": -50.0, "equity_total": -50.0})]).loc["T1"]
    assert m.pbr == -16 and m.per_pbr == -320
    assert m.roe == pytest.approx(-0.8) and m.debt_ratio == pytest.approx(0.2)


def test_debt_without_borrowing_tags_uses_alt_tags_else_zero():   # 차입 태그가 없으면 대체 태그, 그것도 없으면 0
    nodebt = {**BASE_B, "lt_debt": np.nan, "st_debt": np.nan}
    m = _run([_q(cik=1, **BASE_Q), _q(cik=2, **{**BASE_Q, "int_exp": 3.0})],
             [_b(cik=1, **nodebt), _b(cik=2, **{**nodebt, "debt_alt": 70.0})])
    assert m.loc["T1", "debt"] == 0 and m.loc["T2", "debt"] == 70 and m.loc["T2", "debt_ratio"] == pytest.approx(0.07)


def test_zero_revenue_gives_missing_not_inf():
    m = _run([_q(**{**BASE_Q, "revenue": 0.0})], [_b(**{**BASE_B, "inventory": 10.0})]).loc["T1"]
    assert np.isnan(m.psr) and np.isnan(m.inv_sales)


def test_ebit_falls_back_to_pretax_plus_interest_and_negative_ev_is_missing():
    q = {**BASE_Q, "op_income": np.nan, "pretax": 20.0, "int_exp": 5.0}
    m = _run([_q(**q)], [_b(**{**BASE_B, "cash": 5000.0})]).loc["T1"]
    assert m.ebit == 100 and np.isnan(m.ev_ebitda)                      # 못 구하면 결측 (0 으로 채우지 않는다)


def test_universe_floor_and_spac_and_tech_flag():
    m = _run([_q(cik=c, **BASE_Q) for c in (1, 2, 3, 4)], [_b(cik=c, **BASE_B) for c in (1, 2, 3, 4)],
             sics={2: 6770, 3: 7372, 4: 6021}, close=4e6)                 # 시총 4억 달러
    assert m.universe.tolist() == [True, False, True, True]              # 스팩만 제외, 금융(6021) 유지
    assert m.loc["T3", "is_tech"] and not m.loc["T1", "is_tech"]
    small = _run([_q(**BASE_Q)], [_b(**BASE_B)], close=2.99e6)           # 시총 2.99억 달러
    assert not small.loc["T1", "universe"]


ENDS16 = pd.date_range("2022-12-31", periods=16, freq="QE")   # 4년치 분기


def _q16(cik=1, **cols):
    d = pd.DataFrame({"cik": cik, "end": ENDS16, **{m: np.nan for m in DURATION_TAGS}})
    for k, v in cols.items():
        d[k] = v
    return d


def _b16(cik=1, **cols):
    d = pd.DataFrame({"cik": cik, "end": ENDS16[[11, 15]], **{m: np.nan for m in INSTANT_TAGS}})
    for k, v in cols.items():
        d[k] = v
    return d


def test_eps_growth_10y_and_profit_5y_from_annual():
    ann = pd.DataFrame({"cik": 1, "fy_end": pd.to_datetime([f"{y}-12-31" for y in range(2015, 2026)]),
                        "revenue": 100.0, "op_income": 10.0, "net_income": [5.0] * 10 + [-1.0],
                        "eps_dil": [1.0] + [1.2] * 9 + [1.5]})
    m = _run([_q(**BASE_Q)], [_b(**BASE_B)], ann=ann).loc["T1"]
    assert m.eps_growth_10y == pytest.approx(0.5)   # 10년 누적 and not m.profit_5y and m.op_margin_avg5 == pytest.approx(0.1)


def test_dividend_yield_zero_for_non_payers_and_payout():
    m = _run([_q(**{**BASE_Q, "eps_dil": 1.0})], [_b(**BASE_B)]).loc["T1"]
    assert m.div_yield == 0.0
    m = _run([_q(**{**BASE_Q, "eps_dil": 1.0})], [_b(**BASE_B)])
    m2 = m.assign(div_ttm=2.0)                                       # 지표 계산 함수 재사용 확인용: payout = div_ttm / eps TTM
    from metrics import add_dividend_metrics
    m2 = add_dividend_metrics(m2)
    assert m2.loc["T1", "payout"] == pytest.approx(0.5) and m2.loc["T1", "div_yield_now"] == pytest.approx(2 / 8)


def test_gross_margin_not_applicable_for_financials():
    rev = [100.0] * 16
    m = _run([_q16(revenue=rev, op_income=[10.0] * 12 + [12.0] * 4, gross_profit=40.0, net_income=5.0)],
             [_b16(**BASE_B)], sics={1: 6021}).loc["T1"]
    assert np.isnan(m.gross_margin)


def test_magic_formula_inputs():
    b = {**BASE_B, "ppe": 100.0, "st_inv": 0.0}
    m = _run([_q(**BASE_Q)], [_b(**b)]).loc["T1"]
    nwc = max(0.0, (300 - 50 - 0) - (150 - 50))                       # 150
    assert m.roc_magic == pytest.approx(100 / (nwc + 100)) and m.ey_ev == pytest.approx(100 / 950)


def test_equity_falls_back_to_total_minus_noncontrolling():   # AT&T: StockholdersEquity 태그 없이 비지배 포함 자본만 보고
    m = _run([_q(**BASE_Q)], [_b(**{**BASE_B, "equity": np.nan, "equity_total": 450.0, "nci": 50.0})]).loc["T1"]
    assert m.equity == 400 and m.pbr == 2 and m.roe == pytest.approx(0.1)


def test_roic_uses_denominator_rule_not_equity_sign():   # 스펙: 자본 + 이자부채 − 현금 ≤ 0 일 때만 결측
    m = _run([_q(**BASE_Q)], [_b(**{**BASE_B, "equity": -50.0, "equity_total": -50.0})]).loc["T1"]
    assert m.roic == pytest.approx(79 / (-50 + 200 - 50))


def test_missing_sic_does_not_pass_sector_exclusions():
    m = _run([_q(cik=1, **BASE_Q)], [_b(cik=1, **BASE_B)], sics={1: None})
    assert pd.isna(m.loc["T1", "is_tech"]) and pd.isna(m.loc["T1", "is_fin"])


def test_growth_needs_positive_base():   # 적자 → 흑자는 성장률 없음
    from metrics import _growth
    assert np.isnan(_growth(6.39, -0.44)) and np.isnan(_growth(-0.1, -0.5)) and np.isnan(_growth(1.0, 0.0))
    assert _growth(1.0, 2.0) == -0.5


def test_payout_uses_last_fiscal_year_eps():
    ann = pd.DataFrame({"cik": 1, "fy_end": pd.to_datetime(["2025-12-31"]), "revenue": 400.0, "op_income": 100.0,
                        "net_income": 40.0, "eps_dil": [2.0]})
    m = _run([_q(**{**BASE_Q, "eps_dil": 1.0})], [_b(**BASE_B)], ann=ann).assign(div_ttm=1.0)
    from metrics import add_dividend_metrics
    assert add_dividend_metrics(m).loc["T1", "payout"] == pytest.approx(0.5)   # TTM EPS 4 가 아니라 연간 2


def test_fill_fcf_marks_yahoo_source():
    from metrics import fill_fcf
    m = _run([_q(cik=1, **BASE_Q), _q(cik=2, **{**BASE_Q, "capex": np.nan})], [_b(cik=1, **BASE_B), _b(cik=2, **BASE_B)])
    m = fill_fcf(m, pd.Series({"T1": 1.0, "T2": 80.0}))
    assert m.loc["T1", "fcf"] == 64 and m.loc["T1", "fcf_src"] == "sec"
    assert m.loc["T2", "fcf"] == 80 and m.loc["T2", "fcf_src"] == "yahoo" and m.loc["T2", "fcf_yield"] == pytest.approx(0.1)


def test_growth_definitions():   # TTM 전년 대비 / 직전 분기 대비
    rev = [100.0] * 7 + [130.0]
    eps = [1.0] * 6 + [1.5, 2.0]
    m = _run([_q(**{**BASE_Q, "revenue": rev, "eps_dil": eps})], [_b(**BASE_B)]).loc["T1"]
    assert m.rev_growth == pytest.approx(430 / 400 - 1) and m.eps_growth == pytest.approx(5.5 / 4 - 1)   # TTM 전년 대비
    assert m.eps_growth_q == pytest.approx(2 / 1.5 - 1)              # 직전 분기 대비
    assert m.peg == pytest.approx(m.per / 37.5)                      # PER ÷ (EPS 성장률 × 100)


def test_gm_growth_is_gross_profit_yoy_or_revenue_without_cost():   # 총이익(매출 − 매출원가) 전년 동기 대비
    gp = [40.0] * 7 + [44.0]
    m = _run([_q(**{**BASE_Q, "gross_profit": gp})], [_b(**BASE_B)]).loc["T1"]
    assert m.gm_growth == pytest.approx(164 / 160 - 1)
    m = _run([_q(**{**BASE_Q, "revenue": [100.0] * 7 + [120.0]})], [_b(**BASE_B)], sics={1: 6021}).loc["T1"]
    assert m.gm_growth == pytest.approx(420 / 400 - 1)


def _hist_frame(n, **cols):
    d = {"fy_end": pd.date_range("2010-12-31", periods=n, freq="YE"), "revenue": [100 * 1.1 ** k for k in range(n)],
         "op_income": [20.0] * n, "net_income": [10.0] * n, "eps_dil": [1.0 * 1.1 ** k for k in range(n)],
         "equity": [100.0] * n, "debt": [0.0] * n, "cash": [0.0] * n, "ocf": [15.0] * n, "capex": [5.0] * n,
         "sbc": [1.0] * n, "gross_profit": [50.0] * n, "wsh_dil": [10.0] * n, "assets": [200.0] * n,
         "lt_debt": [0.0] * n, "assets_cur": [80.0] * n, "liab_cur": [40.0] * n, "rnd": [np.nan] * n, "int_exp": [1.0] * n}
    d.update(cols)
    return pd.DataFrame(d)


def test_history_windows_need_coverage():
    from metrics import _history
    h = _history(_hist_frame(10))
    assert h["roic_med10"] == pytest.approx(0.158) and h["loss_n10"] == 0 and h["equity_pos10"] is True
    h7 = _history(_hist_frame(7))
    assert np.isnan(h7["roic_med10"]) and np.isnan(h7["loss_n10"]) and h7["profit7"] is True
    h9 = _history(_hist_frame(9))
    assert h9["roic_med10"] == pytest.approx(0.158) and np.isnan(h9["loss_n10"])   # 분포 통계는 8년↑, 셈은 10년 전부


def test_log_fit_slope_and_r2():
    from metrics import _history
    h = _history(_hist_frame(10))
    assert h["rev_slope10"] == pytest.approx(np.log(1.1)) and h["rev_r2_10"] == pytest.approx(1.0)


def test_log_fit_needs_positive_values():
    from metrics import _history
    eps = [1.0 * 1.1 ** k for k in range(10)]; eps[3] = -0.2
    h = _history(_hist_frame(10, eps_dil=eps))
    assert np.isnan(h["eps_slope10"]) and np.isnan(h["eps_r2_10"])


def test_fscore_all_good_is_9():
    from metrics import _history
    f = _hist_frame(2, net_income=[10.0, 20.0], ocf=[15.0, 30.0], lt_debt=[50.0, 40.0], assets_cur=[80.0, 100.0],
                    gross_profit=[50.0, 60.0], revenue=[100.0, 110.0], wsh_dil=[10.0, 10.0])
    assert _history(f)["fscore"] == 9


def test_history_empty_returns_all_nan_keys():
    from metrics import _history, HISTORY_KEYS
    h = _history(None)
    assert set(h) == set(HISTORY_KEYS) and all(np.isnan(v) for v in h.values())


def test_pe_avg5_skips_losses_needs_three():
    from metrics import pe_avg5
    a = pd.DataFrame({"fy_end": pd.to_datetime(["2021-12-31", "2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"]),
                      "eps_dil": [1.0, -1.0, 2.0, 2.0, np.nan]})
    c = pd.Series(20.0, index=pd.date_range("2021-01-31", "2025-12-31", freq="ME"))
    assert pe_avg5(c, a) == pytest.approx((20 + 10 + 10) / 3)
    assert np.isnan(pe_avg5(c, a.iloc[:2]))



def test_nd_ebitda_net_cash_is_zero_and_negative_ebitda_missing():
    from metrics import _derive_leverage
    assert _derive_leverage(10.0, 30.0, 0.0, -5.0) == 0.0
    assert np.isnan(_derive_leverage(50.0, 10.0, 0.0, -5.0))
    assert _derive_leverage(50.0, 10.0, np.nan, 20.0) == 2.0


def test_runway_profitable_is_flag_not_inf():
    from metrics import _runway_ok
    assert _runway_ok(cash=10.0, fcf_q=5.0) is True
    assert _runway_ok(cash=10.0, fcf_q=-1.0) is True and _runway_ok(cash=5.0, fcf_q=-1.0) is False
    assert np.isnan(_runway_ok(cash=np.nan, fcf_q=-1.0))


def test_cross_sectional_peers_and_fallback():
    from metrics import add_cross_sectional
    n = 6
    m = pd.DataFrame({"universe": [True] * (n + 2), "sic": [3570] * n + [2000, 2000],
                      "ebit": [10.0] * (n + 2), "rev_ttm": [100.0] * (n - 1) + [50.0, 100.0, 100.0],
                      "ev_ebitda": 10.0, "ev_s": 2.0, "gross_margin": np.linspace(0.1, 0.8, n + 2), "ret_3y": 0.0,
                      "roe": 0.1, "gp_assets": 0.2, "debt_ratio": 1.0, "rs_raw": np.arange(n + 2, dtype=float),
                      "div_yield_now": [0.0] * 4 + [0.02, 0.03, 0.04, 0.05], "ret_12m": 0.0, "payout": 0.3,
                      "accruals": np.arange(n + 2, dtype=float)}, index=list("ABCDEFGH"))
    out = add_cross_sectional(m)
    assert out.at["A", "peer_n"] == 6 and out.at["F", "opm_gap"] == pytest.approx(0.1 - 0.2)
    assert np.isnan(out.at["G", "opm_gap"])   # 동종 2개 < 5
    assert out.at["H", "rs"] == 100 and out.at["A", "div_yield_med"] == pytest.approx(0.035)
    assert out.accrual_flag.sum() == 1 and out.at["H", "accrual_flag"]
    assert out.at["H", "div_yield_x"] == pytest.approx(0.05 / 0.035)


def test_quarterly_yoy_and_acceleration():
    eps = [1.0, 1.0, 1.0, 1.0, 1.2, 1.5, 1.0, 1.0]   # 최근 분기(1.0) vs 4분기 전(1.0)
    m = _run([_q(**{**BASE_Q, "eps_dil": eps, "revenue": [100.0] * 4 + [110.0, 120.0, 130.0, 150.0]})],
             [_b(**BASE_B)]).loc["T1"]
    assert m.eps_yoy_q == pytest.approx(1.0 / 1.0 - 1) and m.rev_yoy_q == pytest.approx(0.5)
    assert m.rev_accel == pytest.approx(0.5 - 0.3) and m.n_quarters == 8
    assert m.runway_ok == True   # 분기 FCF > 0


def test_derived_valuation_columns():
    m = _run([_q(**BASE_Q)], [_b(**BASE_B)]).loc["T1"]
    assert m.nd_ebitda == pytest.approx(150 / 120) and m.net_cash_mcap == pytest.approx(-150 / 800)
    assert m.fcf_ev == pytest.approx(64 / 950) and m.op_margin == pytest.approx(0.25)
    assert m.accruals == pytest.approx((40 - 80) / 1000) and m.ev_s == pytest.approx(950 / 400)
    assert m.nca_ltd == pytest.approx(1.0)



def test_or_condition_flags():
    from metrics import _or_flags
    m = pd.DataFrame({"rev_yoy_q": [0.25, 0.10, 0.10, np.nan], "rev_accel": [-0.1, 0.05, -0.01, 0.2],
                      "is_innov": [False, True, False, False], "rnd_ratio": [0.01, 0.0, 0.08, np.nan],
                      "op_margin": [0.1, -0.1, -0.1, np.nan], "rev_growth": [0.1, 0.3, 0.3, np.nan], "opm_trend": [0, 0.02, -0.01, 0.1]})
    out = _or_flags(m)
    assert out.rev_ok_oneil.tolist() == [True, True, False, False]
    assert out.innov_ok.tolist() == [False, True, True, False]
    assert out.sac_profit_ok.tolist() == [True, True, False, False]


def test_history_op_pos2():
    from metrics import _history
    assert _history(_hist_frame(3, op_income=[5.0, -1.0, 5.0]))["op_pos2"] is False
    assert _history(_hist_frame(3))["op_pos2"] is True



def test_fscore_no_debt_tag_counts_as_zero_and_scales_partial():
    from metrics import _history
    f = _hist_frame(2, net_income=[10.0, 20.0], ocf=[15.0, 30.0], lt_debt=[np.nan, np.nan], assets_cur=[80.0, 100.0],
                    gross_profit=[np.nan, np.nan], revenue=[100.0, 110.0], wsh_dil=[10.0, 10.0])
    assert _history(f)["fscore"] == 8   # 매출총이익률 항목 없음 → 8개 중 7 통과(레버리지 변화 0 은 미통과) → 7 × 9/8 = 7.9 → 8
    g = _hist_frame(2, assets_cur=[np.nan, np.nan], liab_cur=[np.nan, np.nan], gross_profit=[np.nan, np.nan], ocf=[np.nan, np.nan])
    assert np.isnan(_history(g)["fscore"])   # 계산 가능 항목 7개 미만


def test_derived_fixes_foreign_interest_payout():
    from metrics import _add_derived, METRIC_CFG
    base = {c: np.nan for c in COLUMNS}
    rows = pd.DataFrame([
        {**base, "assets": 100.0, "annual_basis": True, "ni_avg3": 50.0, "eps_avg3": 99.0, "mcap": 1000.0, "close": 1.0, "ebit": 10.0,
         "int_exp_fy": np.nan, "debt": 10.0, "equity": 100.0, "cash": 0.0, "sic": 3711, "name": "x", "gross_margin": 0.5,
         "gm_prev": 0.4, "div_yield_now": 0.05, "yield_min10": 0.02, "yield_max10": 0.04, "yield_avg10": 0.03},
        {**base, "assets": 100.0, "annual_basis": False, "ni_avg3": 50.0, "eps_avg3": 2.0, "mcap": 1000.0, "close": 20.0, "ebit": -5.0,
         "int_exp_fy": 0.0, "debt": 0.0, "equity": 100.0, "cash": 0.0, "sic": 3711, "name": "y", "gross_margin": 0.5,
         "gm_prev": np.nan, "div_yield_now": 0.03, "yield_min10": 0.02, "yield_max10": 0.04, "yield_avg10": 0.03}],
        index=["F", "D"])
    m = _add_derived(rows, METRIC_CFG)
    assert m.at["F", "ep3"] == pytest.approx(0.05) and m.at["D", "ep3"] == pytest.approx(0.1)   # 외국 기업은 순이익/시총
    assert m.at["F", "int_cover"] == 100 and np.isnan(m.at["D", "int_cover"])                  # 이자 없음 + 흑자 = 상한
    assert m.at["F", "debt_equity"] == pytest.approx(0.1)
    assert m.at["F", "gm_chg"] == pytest.approx(0.1) and np.isnan(m.at["D", "gm_chg"])
    assert m.at["F", "yield_pos10"] == 1.0 and m.at["D", "yield_pos10"] == pytest.approx(0.5)  # 현재 수익률 기준, 0~1
    assert m.at["D", "yield_rel10"] == pytest.approx(1.0)


def test_payout_pct_population_is_dividend_payers():
    from metrics import add_cross_sectional
    m = pd.DataFrame({"universe": True, "sic": 3570, "ebit": 1.0, "rev_ttm": 10.0, "ev_ebitda": 1.0, "ev_s": 1.0,
                      "gross_margin": 0.3, "ret_3y": 0.0, "roe": 0.1, "gp_assets": 0.1, "debt_ratio": 0.1, "rs_raw": 0.0,
                      "div_yield_now": 0.0, "ret_12m": 0.0, "accruals": 0.0,
                      "payout": [0.0, 0.0, 0.0, 0.2, 0.4]}, index=list("ABCDE"))   # 무배당 = 0
    out = add_cross_sectional(m)
    assert out.at["E", "payout_pct"] == 100 and out.at["D", "payout_pct"] == 50



def test_ltd_ni_debt_free_is_zero():   # 장기부채 태그 없음 = 무차입 → 버핏 '장기부채 ≤ 순이익 5배' 통과
    from metrics import _add_derived, METRIC_CFG
    base = {c: np.nan for c in COLUMNS}
    m = pd.DataFrame([{**base, "assets": 100.0, "annual_basis": False, "lt_debt": np.nan, "ni_ttm": 10.0, "mcap": 100.0,
                       "close": 1.0, "sic": 3711, "name": "x"}], index=["A"])
    assert _add_derived(m, METRIC_CFG).at["A", "ltd_ni"] == 0


def test_ttm_falls_back_to_latest_fiscal_year():   # COST(12·16주 분기)·XOM(분기 공백): 분기 TTM 을 못 만들면 최근 회계연도 값
    q = _q(**{**BASE_Q, "revenue": [100.0] * 7 + [np.nan], "ocf": [20.0] * 7 + [np.nan]})
    ann = pd.DataFrame({"cik": [1], "fy_end": [pd.Timestamp("2026-06-30")], "revenue": [500.0], "op_income": [90.0],
                        "net_income": [45.0], "eps_dil": [0.45], "da": [10.0], "ocf": [70.0], "capex": [20.0],
                        "sbc": [1.0], "gross_profit": [200.0], "rnd": [np.nan], "int_exp": [2.0], "pretax": [50.0],
                        "wsh_dil": [100.0]})
    m = _run([q], [_b(**BASE_B)], ann=ann).loc["T1"]
    assert m.rev_ttm == 500 and m.ocf_ttm == 70 and m.fcf == 50 and m.ttm_src == "FY"
    m2 = _run([_q(**BASE_Q)], [_b(**BASE_B)], ann=ann).loc["T1"]
    assert m2.rev_ttm == 400 and m2.ttm_src == "Q"   # 분기 TTM 이 있으면 그대로


def test_ff12_industry_mapping():   # Fama-French 12 산업 — 업종 쏠림 상한용
    from metrics import ff12
    assert [ff12(s) for s in (1311, 2911, 3674, 7372, 6021, 2834, 4911, 5331, 3711, 4412)] == \
        ["Enrgy", "Enrgy", "BusEq", "BusEq", "Money", "Hlth", "Utils", "Shops", "Durbl", "Other"]
    assert ff12(None) is None


def test_history_roa_average():
    from metrics import _history
    h = _history(_hist_frame(10))
    assert h["roa_avg10"] == pytest.approx(10 / 200)
    assert np.isnan(_history(_hist_frame(7))["roa_avg10"])



def test_fill_fcf_refreshes_fcf_ratios():   # 야후로 채운 FCF 가 FCF/EV·FCF 마진 등에도 반영
    from metrics import fill_fcf
    m = _run([_q(**{**BASE_Q, "capex": np.nan})], [_b(**BASE_B)])
    assert np.isnan(m.at["T1", "fcf_ev"])
    m2 = fill_fcf(m, pd.Series({"T1": 95.0}))
    assert m2.at["T1", "fcf_ev"] == pytest.approx(95 / 950) and m2.at["T1", "fcf_margin"] == pytest.approx(95 / 400)


def test_fy_fallback_does_not_mix_growth_periods():   # 회계연도 값으로 대체하면 분기 TTM 기준 성장률은 결측
    q = _q(**{**BASE_Q, "revenue": [100.0] * 7 + [np.nan]})
    ann = pd.DataFrame({"cik": [1], "fy_end": [pd.Timestamp("2026-06-30")], "revenue": [500.0], "op_income": [90.0],
                        "net_income": [45.0], "eps_dil": [0.45], "da": [10.0], "ocf": [70.0], "capex": [20.0],
                        "sbc": [1.0], "gross_profit": [200.0], "rnd": [np.nan], "int_exp": [2.0], "pretax": [50.0],
                        "wsh_dil": [100.0]})
    m = _run([q], [_b(**BASE_B)], ann=ann).loc["T1"]
    assert m.ttm_src == "FY" and np.isnan(m.rev_growth) and np.isnan(m.eps_growth) and np.isnan(m.rev_cagr3)


def test_history_aligns_by_fiscal_year_not_row():   # FY 하나가 빠지면 10년 셈은 결측, 10년 전 값은 진짜 10년 전
    f = _hist_frame(11).drop(index=5).reset_index(drop=True)   # 11개 중 한 해 빠짐 → 10행
    h = __import__("metrics")._history(f)
    assert np.isnan(h["loss_n10"]) and h["rev_cagr10"] == pytest.approx(0.1)   # 양 끝(2020·2010)은 있으므로 진짜 10년 CAGR
