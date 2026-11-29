import numpy as np
import pandas as pd
import pytest

from fundamentals import annual, attach_balance, balance, classify, crypto_gl, dedupe, quarterize, quarterly


def _f(rows, cik=1, tag="Revenues"):
    return pd.DataFrame([{"cik": cik, "tag": tag, "start": pd.Timestamp(s), "end": pd.Timestamp(e),
                          "val": float(v), "filed": pd.Timestamp(f), "form": "10-Q"} for s, e, v, f in rows])


def test_classify():
    assert [classify(d) for d in (91, 182, 273, 364, 371, 45)] == ["Q", "6M", "9M", "FY", "FY", None]


def test_ytd_differencing_calendar_year():
    g = _f([("2025-01-01", "2025-03-31", 10, "2025-05-01"), ("2025-01-01", "2025-06-30", 25, "2025-08-01"),
            ("2025-01-01", "2025-09-30", 45, "2025-11-01"), ("2025-01-01", "2025-12-31", 70, "2026-02-20")])
    assert quarterize(g).tolist() == [10, 15, 20, 25]


def test_fiscal_year_starting_february():
    g = _f([("2025-02-01", "2025-04-30", 10, "2025-06-01"), ("2025-02-01", "2025-07-31", 25, "2025-09-01"),
            ("2025-02-01", "2025-10-31", 45, "2025-12-01"), ("2025-02-01", "2026-01-31", 70, "2026-03-20")])
    q = quarterize(g)
    assert q.tolist() == [10, 15, 20, 25]
    assert q.index[-1] == pd.Timestamp("2026-01-31")


def test_direct_quarter_wins_over_derived():
    g = _f([("2025-01-01", "2025-03-31", 10, "2025-05-01"), ("2025-04-01", "2025-06-30", 16, "2025-08-01"),
            ("2025-01-01", "2025-06-30", 25, "2025-08-01")])
    assert quarterize(g).tolist() == [10, 16]


def test_q4_from_three_quarters_without_9m():
    g = _f([("2025-01-01", "2025-03-31", 10, "2025-05-01"), ("2025-04-01", "2025-06-30", 15, "2025-08-01"),
            ("2025-07-01", "2025-09-30", 20, "2025-11-01"), ("2025-01-01", "2025-12-31", 70, "2026-02-20")])
    assert quarterize(g).tolist() == [10, 15, 20, 25]


def test_missing_piece_stays_nan_not_interpolated():
    g = _f([("2025-01-01", "2025-03-31", 10, "2025-05-01"), ("2025-01-01", "2025-12-31", 70, "2026-02-20")])
    assert quarterize(g).tolist() == [10]   # Q2·Q3·Q4 를 지어내지 않는다


def test_restatement_uses_latest_filed():
    g = _f([("2025-01-01", "2025-03-31", 10, "2025-05-01"), ("2025-01-01", "2025-03-31", 12, "2026-02-20")])
    assert dedupe(g).val.tolist() == [12]


def test_quarterly_tag_with_more_coverage_wins_each_period():
    # 분기 단위 태그 대체를 버림: 커버리지 많은 태그(SalesRevenueNet 2건)가 기간마다 우선, 빈 기간만 하위 태그.
    # 이유: 한두 건 튀는 상위 태그가 올바른 주력 태그를 덮어쓰는 사고(VSAT) 방지.
    facts = pd.concat([
        _f([("2017-10-01", "2017-12-31", 5, "2018-02-01"), ("2018-01-01", "2018-03-31", 7, "2018-05-01")],
           tag="SalesRevenueNet"),
        _f([("2018-01-01", "2018-03-31", 6, "2018-05-01")], tag="RevenueFromContractWithCustomerExcludingAssessedTax"),
        _f([("2018-01-01", "2018-03-31", 2, "2018-05-01")], tag="OperatingIncomeLoss"),
        _f([("2018-01-01", "2018-03-31", 1, "2018-05-01")], tag="DepreciationDepletionAndAmortization"),
    ])
    q = quarterly(facts)
    assert q.revenue.tolist() == [5, 7]
    assert np.isnan(q.ebitda.iloc[0]) and q.ebitda.iloc[1] == 3
    assert list(q.columns[:2]) == ["cik", "end"]


def test_quarterly_stray_value_in_top_tag_does_not_override():   # VSAT
    rfc = "RevenueFromContractWithCustomerExcludingAssessedTax"
    facts = pd.concat([
        _f([("2022-01-01", "2022-03-31", 600, "2022-05-01"), ("2022-04-01", "2022-06-30", 620, "2022-08-01"),
            ("2022-07-01", "2022-09-30", 640, "2022-11-01"), ("2022-10-01", "2022-12-31", 664, "2023-02-01")], tag=rfc),
        _f([("2022-10-01", "2022-12-31", 55.8, "2023-02-01")], tag="Revenues"),
    ])
    assert quarterly(facts).revenue.tolist() == [600, 620, 640, 664]


def test_quarterly_merges_tags_before_ytd_differencing():   # CECO: Q1 은 DDA, 6M 은 DA
    facts = pd.concat([
        _f([("2025-01-01", "2025-03-31", 10, "2025-05-01")], tag="DepreciationDepletionAndAmortization"),
        _f([("2025-01-01", "2025-06-30", 25, "2025-08-01")], tag="DepreciationAndAmortization"),
    ])
    assert quarterly(facts).da.tolist() == [10, 15]


def test_quarterly_tag_tie_follows_usd_tags_order():
    facts = pd.concat([
        _f([("2025-01-01", "2025-03-31", 9, "2025-05-01")], tag="SalesRevenueNet"),
        _f([("2025-01-01", "2025-03-31", 8, "2025-05-01")], tag="Revenues"),
    ])
    assert quarterly(facts).revenue.tolist() == [8]


def test_q4_tagged_3m_with_full_year_value_is_dropped():   # NI: 10-K 가 FY 값을 3M Q4 로 태깅
    g = _f([("2024-01-01", "2024-03-31", 1100, "2024-05-01"), ("2024-01-01", "2024-06-30", 2400, "2024-08-01"),
            ("2024-01-01", "2024-09-30", 3743.2, "2024-11-01"), ("2024-01-01", "2024-12-31", 5282.9, "2025-02-20"),
            ("2024-10-01", "2024-12-31", 5282.9, "2025-02-20")])
    g.loc[g.index[-1], "form"] = "10-K"
    q = quarterize(g)
    assert q[pd.Timestamp("2024-12-31")] == pytest.approx(1539.7)
    assert q.tolist()[:3] == pytest.approx([1100, 1300, 1343.2])


def test_fake_fy_row_from_other_form_keeps_real_10q_quarter():   # CIK 1009891: S-4 가 분기값을 364일 FY 로 태깅
    g = _f([("2026-01-01", "2026-03-31", 11.606, "2026-05-01"), ("2025-04-01", "2026-03-31", 11.606, "2026-06-01")])
    g.loc[1, "form"] = "S-4"
    assert quarterize(g)[pd.Timestamp("2026-03-31")] == 11.606


def test_genuine_q4_3m_row_from_10k_is_kept():
    g = _f([("2024-01-01", "2024-03-31", 10, "2024-05-01"), ("2024-01-01", "2024-06-30", 25, "2024-08-01"),
            ("2024-01-01", "2024-09-30", 45, "2024-11-01"), ("2024-01-01", "2024-12-31", 70, "2025-02-20"),
            ("2024-10-01", "2024-12-31", 26, "2025-02-20")])
    g.loc[g.index[-1], "form"] = "10-K"
    assert quarterize(g)[pd.Timestamp("2024-12-31")] == 26


def test_quarterly_adj_ebitda_adds_sbc():
    facts = pd.concat([
        _f([("2018-01-01", "2018-03-31", -10, "2018-05-01")], tag="OperatingIncomeLoss"),
        _f([("2018-01-01", "2018-03-31", 3, "2018-05-01")], tag="DepreciationDepletionAndAmortization"),
        _f([("2018-01-01", "2018-03-31", 12, "2018-05-01")], tag="ShareBasedCompensation"),
    ])
    q = quarterly(facts)
    assert q.ebitda.iloc[0] == -7 and q.adj_ebitda.iloc[0] == 5
    assert list(q.columns[:2]) == ["cik", "end"] and list(q.columns[-4:]) == ["special", "ebitda", "adj_ebitda", "annual_basis"]


def test_adj_ebitda_without_sbc_equals_ebitda():
    facts = pd.concat([
        _f([("2018-01-01", "2018-03-31", 25, "2018-05-01")], tag="OperatingIncomeLoss"),
        _f([("2018-01-01", "2018-03-31", 5, "2018-05-01")], tag="DepreciationDepletionAndAmortization"),
    ])
    q = quarterly(facts)
    assert q.adj_ebitda.iloc[0] == 30 and q.adj_ebitda.iloc[0] == q.ebitda.iloc[0]


def test_negative_derived_revenue_becomes_nan():
    g = _f([("2025-01-01", "2025-03-31", 10, "2025-05-01"), ("2025-01-01", "2025-06-30", 25, "2025-08-01"),
            ("2025-01-01", "2025-09-30", 45, "2025-11-01"), ("2025-01-01", "2025-12-31", 40, "2026-02-20")])
    q = quarterly(g)
    assert q.revenue.tolist()[:3] == [10, 15, 20]
    assert q.loc[q.end == pd.Timestamp("2025-12-31"), "revenue"].isna().all()


from fundamentals import breakeven_q, cagr, latest_shares, snapshot, ttm_at


def _q(vals, start="2023-03-31", col="revenue"):
    return pd.DataFrame({"cik": 1, "end": pd.date_range(start, periods=len(vals), freq="QE"), col: vals})


def test_ttm_at_requires_contiguous_complete():
    g = _q([1.0, 2, 3, 4, 5])
    assert ttm_at(g, "revenue", 4) == 14
    assert np.isnan(ttm_at(g, "revenue", 2))                       # 4분기 미만
    assert np.isnan(ttm_at(_q([1.0, np.nan, 3, 4]), "revenue", 3))  # 중간 결측
    gap = g.drop(index=2).reset_index(drop=True)                    # 한 분기 통째로 빠짐
    assert np.isnan(ttm_at(gap, "revenue", 3))


def test_cagr():
    assert abs(cagr(121.0, 100.0, 2) - 0.10) < 1e-9
    assert np.isnan(cagr(100.0, 0.0, 3)) and np.isnan(cagr(100.0, -5.0, 3)) and np.isnan(cagr(100.0, np.nan, 3))


def test_breakeven_q():   # 전년 동기 대비 적자 축소 속도로 직선 외삽 (영상 NTRA 8.8분기, SPCX 26Q3 재현)
    assert breakeven_q(-75.8, -110.4) == pytest.approx(8.76, abs=0.01)
    assert breakeven_q(-143.0, -970.0) == pytest.approx(0.69, abs=0.01)
    assert breakeven_q(5.0, -10.0) == 0
    assert breakeven_q(-30.0, -10.0) is None and breakeven_q(-10.0, np.nan) is None and breakeven_q(np.nan, -10.0) is None


def test_latest_shares_prefers_weighted_when_classes_missing():
    f = pd.DataFrame({"cik": [1, 1, 2], "tag": ["shares_dei", "shares_wavg", "shares_gaap"],
                      "end": pd.to_datetime(["2026-07-01"] * 3), "val": [100.0, 200.0, 50.0],
                      "filed": pd.to_datetime(["2026-08-01"] * 3)})
    s = latest_shares(f)
    assert s[1] == 200 and s[2] == 50


def test_snapshot_metrics():
    n = 16                                       # 2023-03-31 … 2026-12-31
    rev = [25.0] * 4 + [30.0] * 8 + [43.2] * 4  # TTM 100 → 172.8 = 3년 CAGR 20%
    g = _q(rev).assign(op_income=[5.0] * (n - 5) + [-50.0, -40.0, -30.0, -20.0, -10.0], sbc=10.0, ocf=1.0, da=1.0, net_income=-1.0)
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    s = snapshot(g, pd.Timestamp("2027-01-15")).iloc[0]
    assert abs(s.rev_cagr - 0.20) < 1e-6
    assert not s.stale and s.breakeven_q == 1 and s.breakeven_at == "2027Q1"
    assert abs(s.sbc_ratio - 40 / 172.8) < 1e-9
    assert len(s.op_income_8q) == 8 and s.ends_8q[-1] == "2026-12-31"
    assert snapshot(g, pd.Timestamp("2027-06-30")).iloc[0].stale
    assert s.adj_ebitda_q == s.ebitda_q + 10.0


def test_snapshot_gap_keeps_year_ago_lookup_but_blocks_qoq():
    n = 16
    rev = [25.0] * 4 + [30.0] * 8 + [43.2] * 4
    g = _q(rev).assign(op_income=[5.0] * (n - 5) + [-50.0, -40.0, -30.0, -20.0, -10.0], sbc=10.0, ocf=1.0, da=1.0, net_income=-1.0)
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    g = g.drop(index=n - 2).reset_index(drop=True)   # 마지막 세 분기 사이에 한 분기 공백
    s = snapshot(g, pd.Timestamp("2027-01-15")).iloc[0]
    assert s.breakeven_q == 1                                # 전년 동기는 날짜로 찾는다


def test_snapshot_huge_breakeven_has_no_date():
    n = 16
    rev = [30.0] * 16
    oi = [5.0] * (n - 5) + [-1e9, -1e9, -1e9, -1e9 + 1, -1e9 + 2]
    g = _q(rev).assign(op_income=oi, sbc=10.0, ocf=1.0, da=1.0, net_income=-1.0)
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    s = snapshot(g, pd.Timestamp("2027-01-15")).iloc[0]
    assert s.breakeven_q > 40 and s.breakeven_at is None


def _snap_g(oi):
    g = _q([10.0] * len(oi)).assign(op_income=oi, sbc=1.0, ocf=1.0, da=1.0, net_income=-1.0)
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    return g


def test_quarterly_ignores_proxy_filings():   # STLN·RBRK: DEF 14A 가 연간 순이익을 다른 단위로 다시 보고
    rows = [("2025-01-01", "2025-03-31", -10, "2025-05-01"), ("2025-01-01", "2025-06-30", -20, "2025-08-01"),
            ("2025-01-01", "2025-09-30", -30, "2025-11-01"), ("2025-01-01", "2025-12-31", -40, "2026-03-01")]
    proxy = _f([("2025-01-01", "2025-12-31", 40000, "2026-04-30")], tag="NetIncomeLoss").assign(form="DEF 14A")
    q = quarterly(pd.concat([_f(rows, tag="NetIncomeLoss"), proxy]))
    assert q.net_income.tolist() == [-10, -10, -10, -10]


def test_da_falls_back_to_depreciation_plus_intangible_amortization():   # FSLY·LASR: 합산 태그 없음
    facts = pd.concat([
        _f([("2018-01-01", "2018-03-31", -10, "2018-05-01")], tag="OperatingIncomeLoss"),
        _f([("2018-01-01", "2018-03-31", 3, "2018-05-01")], tag="Depreciation"),
        _f([("2018-01-01", "2018-03-31", 2, "2018-05-01")], tag="AmortizationOfIntangibleAssets"),
        _f([("2018-01-01", "2018-03-31", -10, "2018-05-01")], tag="OperatingIncomeLoss", cik=2),
        _f([("2018-01-01", "2018-03-31", 3, "2018-05-01")], tag="Depreciation", cik=2),
        _f([("2018-01-01", "2018-03-31", 9, "2018-05-01")], tag="DepreciationDepletionAndAmortization", cik=3),
        _f([("2018-01-01", "2018-03-31", 3, "2018-05-01")], tag="Depreciation", cik=3),
    ])
    q = quarterly(facts).set_index("cik")
    assert q.da.tolist() == [5, 3, 9] and q.ebitda.tolist()[:2] == [-5, -7]


def test_year_ago_is_found_by_date_not_row_position():   # SPCX: 상장 직후라 올해 분기와 전년 동기 두 행뿐
    g = pd.DataFrame({"cik": 1, "end": pd.to_datetime(["2025-06-30", "2026-06-30"]), "revenue": [4071.0, 7814.0],
                      "op_income": [-970.0, -143.0], "sbc": [463.0, 831.0], "ocf": np.nan, "da": np.nan,
                      "net_income": np.nan, "ebitda": np.nan, "adj_ebitda": np.nan})
    s = snapshot(g, pd.Timestamp("2026-10-05")).iloc[0]
    assert s.rev_yoy_q == pytest.approx(7814 / 4071 - 1) and s.op_ex_y1 == -970
    assert s.breakeven_q == pytest.approx(0.69, abs=0.01) and s.breakeven_at == "2026Q3"
    assert np.isnan(s.op_ttm)                                           # 직전 분기는 없다


def test_breakeven_margin_q():   # 영업이익률 개선 속도 기준 — Part 2 '추정 흑자전환 8분기 이내' 필터용
    g = _q([100.0] * 7 + [150.0]).assign(op_income=[-40.0] * 4 + [-30.0] * 4, sbc=10.0, ocf=1.0, da=1.0, net_income=-1.0)
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    s = snapshot(g, pd.Timestamp("2025-01-15")).iloc[0]
    assert s.breakeven_margin_q == pytest.approx(4.0)                   # -40% → -20%: 분기당 5%p, 남은 20%p
    assert s.breakeven_q == pytest.approx(12.0)                         # 금액 기준: -40 → -30


def test_special_items_take_largest_impairment_plus_restructuring_and_acquisition_costs():
    one = lambda v, tag: _f([("2018-01-01", "2018-03-31", v, "2018-05-01")], tag=tag)
    q = quarterly(pd.concat([one(-100, "OperatingIncomeLoss"), one(60, "GoodwillImpairmentLoss"),
                             one(70, "AssetImpairmentCharges"),          # 영업권 손상을 포함해 보고하는 회사가 있어 합산하지 않는다
                             one(5, "RestructuringCharges"), one(3, "BusinessCombinationAcquisitionRelatedCosts")]))
    assert q.special.iloc[0] == 73                                       # 구조조정에 손상이 포함되기도 해 max(손상, 구조조정) + 인수
    q = quarterly(pd.concat([one(-100, "OperatingIncomeLoss"), one(40, "ImpairmentOfOilAndGasProperties")]))   # VNOM
    assert q.special.iloc[0] == 40
    q = quarterly(pd.concat([one(-100, "OperatingIncomeLoss"), one(90, "ImpairmentOfLongLivedAssetsToBeDisposedOf")]))   # RIG
    assert q.special.iloc[0] == 90


def test_sbc_spike_counts_as_special():   # HNGE·CHYM·FIG: 상장 분기에 주식보상이 한꺼번에 인식된다
    n = 8
    rows = lambda vals, tag: _f([(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d"), v, (e + pd.Timedelta(days=30)).strftime("%Y-%m-%d"))
                                 for s, e, v in zip(pd.date_range("2024-01-01", periods=n, freq="QS"),
                                                    pd.date_range("2024-03-31", periods=n, freq="QE"), vals)], tag=tag)
    q = quarterly(pd.concat([rows([10, 10, 10, 10, 10, 500, 12, 12], "ShareBasedCompensation"),
                             rows([-5] * n, "OperatingIncomeLoss")]))
    assert q.special.tolist() == [0, 0, 0, 0, 0, 490, 0, 0]              # 중앙값 10 의 3배를 넘으면 평소 수준(10) 초과분 전부


def test_turn_ignores_one_off_charges_and_counts_prior_losses():
    t = pd.Timestamp("2027-01-15")
    g = _snap_g([5, 5, 5, 5, -90, 5, 5, 5, 30]).assign(special=[0, 0, 0, 0, 100, 0, 0, 0, 0])   # 손상차손을 빼면 전년 동기도 흑자
    s = snapshot(g, t).iloc[0]
    assert s.turn_op == "" and s.loss_q_8 == 0
    s = snapshot(_snap_g([5, 5, 5, 5, -90, -3, -2, -1, 30]), t).iloc[0]
    assert s.turn_op == "QoQ/YoY/TTM" and s.loss_q_8 == 4


def test_breakeven_uses_income_before_one_off_charges():   # FIG: 전년 동기 상장 비용 때문에 '급격한 개선'으로 보이는 착시
    g = _q([100.0] * 8).assign(op_income=[-500.0, -20, -20, -20, -20, -20, -20, -20], sbc=1.0, ocf=1.0, da=1.0,
                               net_income=-1.0, special=[480.0, 0, 0, 0, 0, 0, 0, 0])
    g = g.iloc[[0, 1, 2, 3, 4]].reset_index(drop=True)                   # 최신 분기 -20, 전년 동기 -500(일회성 480 포함)
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    s = snapshot(g, pd.Timestamp("2024-05-15")).iloc[0]
    assert np.isnan(s.breakeven_margin_q) and np.isnan(s.breakeven_q)    # -20 → -20: 개선 없음


def test_crypto_gl_takes_latest_quarter_magnitude():
    f = pd.concat([_f([("2026-04-01", "2026-06-30", 900, "2026-08-01"), ("2026-07-01", "2026-09-30", 300, "2026-11-01"),
                       ("2026-07-01", "2026-09-30", 500, "2026-11-01"), ("2026-01-01", "2026-09-30", 2000, "2026-11-01")], tag="crypto_gl"),
                   _f([("2025-09-01", "2026-08-31", 6000, "2026-10-20")], cik=2, tag="crypto_gl"),
                   _f([("2026-07-01", "2026-09-30", 50, "2026-11-01")], cik=3)])
    assert crypto_gl(f).to_dict() == {1: 500.0, 2: 1500.0}               # 분기 값 우선, 연간 값이면 분기 평균


def test_turn_types():   # 영상 슬라이드 50: QoQ 흑전 / YoY 흑전 / TTM 흑전(한 분기 전 TTM 적자)
    t = pd.Timestamp("2027-01-15")
    turn = lambda oi: snapshot(_snap_g(oi), t).iloc[0]
    assert turn([5, 5, 5, 5, 5, 5, 5, -5, 30]).turn_op == "QoQ"
    assert turn([5, 5, 5, 5, -5, 5, 5, 5, 30]).turn_op == "YoY"
    assert turn([5, 5, 5, 5, 1, -100, 5, 5, 200]).turn_op == "TTM"
    assert turn([5, 5, 5, 5, -5, 5, 5, -5, 30]).turn_op == "QoQ/YoY"
    assert turn([5, 5, 5, 5, 5, 5, 5, 5, 30]).turn_op == ""
    assert turn([5, 5, 5, 5, 5, 5, 5, -5, -1]).turn_op == ""          # 아직 적자
    s = turn([5, 5, 5, 5, 5, 5, 5, -0.5, 30])                         # da=1 → EBITDA 는 직전에도 흑자
    assert s.turn_op == "QoQ" and s.turn_ebitda == ""
    assert turn([-1, -1, 5, 30]).turn_op == ""                        # 이력 부족


def test_snapshot_yoy_and_margin_fields():
    g = _q([100.0] * 7 + [150.0]).assign(op_income=[-40.0] * 4 + [-30.0] * 4, sbc=10.0, ocf=1.0, da=1.0,
                                         net_income=[-1.0] * 6 + [2.0, 3.0])
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    s = snapshot(g, pd.Timestamp("2025-01-15")).iloc[0]
    assert s.rev_yoy_q == pytest.approx(0.5) and s.rev_yoy_ttm == pytest.approx(0.125)
    assert s.op_ttm == -120 and s.op_ex_y1 == -40 and s.op_ex_q == -30
    assert s.op_margin_q == pytest.approx(-0.2) and s.op_margin_y1 == pytest.approx(-0.4)
    assert s.adj_op_margin_q == pytest.approx(-20 / 150) and s.adj_op_margin_y1 == pytest.approx(-0.3)
    assert s.ni_ttm == 3 and s.ni_2q_pos
    assert not snapshot(g.assign(net_income=[-1.0] * 7 + [3.0]), pd.Timestamp("2025-01-15")).iloc[0].ni_2q_pos


def test_cagr_fallback_uses_available_history():
    t = pd.Timestamp("2025-01-15")
    g = _snap_g([5.0] * 8).assign(revenue=[25.0] * 4 + [37.5] * 4)   # 4분기 전 TTM 100 → 최신 150
    a = snapshot(g, t, years=3).iloc[0]
    b = snapshot(g, t, years=3, cagr_fallback=True).iloc[0]
    assert np.isnan(a.rev_cagr) and np.isnan(a.rev_cagr_years)
    assert b.rev_cagr == pytest.approx(0.5) and b.rev_cagr_years == 1


def test_one_off_charges_are_sane():   # SEC 원본 오류: 음수 손상차손(YTD 차분), 매출의 수십만 배 SBC(ASBP)
    one = lambda v, tag: _f([("2018-01-01", "2018-03-31", v, "2018-05-01")], tag=tag)
    base = [one(100, "Revenues"), one(-10, "OperatingIncomeLoss")]
    q = quarterly(pd.concat(base + [one(-50, "AssetImpairmentCharges")]))
    assert q.special.iloc[0] == 0                                        # 음수 손상차손은 결측 취급
    q = quarterly(pd.concat(base + [one(1e10, "ShareBasedCompensation")]))
    assert np.isnan(q.sbc.iloc[0])                                       # SBC > 총비용(매출 − 영업이익 = 110) 은 불가능
    q = quarterly(pd.concat(base + [one(500, "GoodwillImpairmentLoss")]))
    assert q.special.iloc[0] == 110                                      # 일회성 비용도 총비용을 넘을 수 없다


def test_sbc_spike_needs_a_nonzero_baseline():
    n = 8
    rows = lambda vals, tag: _f([(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d"), v, (e + pd.Timedelta(days=30)).strftime("%Y-%m-%d"))
                                 for s, e, v in zip(pd.date_range("2024-01-01", periods=n, freq="QS"),
                                                    pd.date_range("2024-03-31", periods=n, freq="QE"), vals)], tag=tag)
    q = quarterly(pd.concat([rows([0, 0, 0, 0, 5, 0, 0, 0], "ShareBasedCompensation"), rows([-5] * n, "OperatingIncomeLoss")]))
    assert q.special.tolist() == [0] * n                                 # 평소 0 이면 '급증'을 판단할 근거가 없다


def test_one_off_charge_reported_only_in_q3_ytd():   # 상반기엔 손상이 없어 6M 값이 없다 → 9M 값이 곧 3분기 값
    f = pd.concat([_f([("2025-01-01", "2025-09-30", 200, "2025-11-01"), ("2025-01-01", "2025-12-31", 200, "2026-02-20")],
                      tag="GoodwillImpairmentLoss"),
                   _f([("2025-07-01", "2025-09-30", -150, "2025-11-01"), ("2025-10-01", "2025-12-31", 10, "2026-02-20")],
                      tag="OperatingIncomeLoss")])
    q = quarterly(f)
    assert q.imp_gw.tolist() == [200, 0] and q.special.tolist() == [200, 0]


def test_revenue_is_not_zero_filled_when_ytd_is_missing():   # 영(0) 채움은 일회성 비용 태그에만
    q = quarterize(_f([("2025-01-01", "2025-09-30", 45, "2025-11-01")]))
    assert q.empty


def test_breakeven_at_follows_the_margin_measure_part2_filters_on():
    g = _q([100.0] * 7 + [150.0]).assign(op_income=[-40.0] * 4 + [-30.0] * 4, sbc=10.0, ocf=1.0, da=1.0, net_income=-1.0)
    g["ebitda"] = g.op_income + g.da
    g["adj_ebitda"] = g.ebitda + g.sbc
    s = snapshot(g, pd.Timestamp("2025-01-15")).iloc[0]
    assert s.breakeven_margin_q == pytest.approx(4.0) and s.breakeven_at == "2025Q4"   # 2024-12-31 + 4분기


def test_profit_run_counts_latest_consecutive_profitable_quarters():   # 일회성 비용 제외 기준
    t = pd.Timestamp("2027-01-15")
    run = lambda oi, **kw: snapshot(_snap_g(oi).assign(**kw), t).iloc[0].profit_run
    assert run([5, 5, -3, -2, -1, 4, 6]) == 2
    assert run([5, 5, -3, -2, -1, -4, 6]) == 1
    assert run([5, 5, 5]) == 3 and run([5, 5, -1]) == 0
    assert run([5, 5, -1, 6], special=[0, 0, 3, 0]) == 4               # 손상차손만큼 되돌리면 그 분기도 흑자


def test_acquisition_spend_sums_last_three_years():   # 인수 지출은 있는 분기에만 태깅된다 → 없는 분기는 0
    g = _snap_g([5.0] * 14).assign(acq_cash=[np.nan, 100.0] + [np.nan] * 5 + [30.0] + [np.nan] * 5 + [20.0])
    assert snapshot(g, pd.Timestamp("2027-01-15")).iloc[0].acq_3y == 50   # 최근 12분기 안: 30 + 20


def test_balance_takes_latest_filed_instant_per_quarter_end():
    f = pd.DataFrame([{"cik": 1, "tag": "AssetsCurrent", "start": pd.NaT, "end": pd.Timestamp("2026-06-30"),
                       "val": v, "filed": pd.Timestamp(d), "form": "10-Q"} for v, d in ((70, "2026-08-01"), (75, "2026-11-01"))])
    b = balance(f)
    assert b.loc[0, "assets_cur"] == 75 and np.isnan(b.loc[0, "inventory"])


def test_quarterly_fills_gross_profit_from_cost_on_same_period_and_drops_absurd_margin():
    one = lambda v, tag, e="2026-06-30", s="2026-04-01": _f([(s, e, v, "2026-08-01")], tag=tag)
    q = quarterly(pd.concat([one(100, "Revenues"), one(60, "CostOfServices")]))
    assert q.gross_profit.iloc[0] == 40
    q = quarterly(pd.concat([one(100, "Revenues"), one(570, "GrossProfit")]))   # 옛 매출 태그 + 최신 매출총이익 버그 형태
    assert np.isnan(q.gross_profit.iloc[0])


def test_annual_keeps_fiscal_year_values_only():
    f = pd.concat([_f([("2024-01-01", "2024-12-31", 10, "2025-02-20"), ("2025-01-01", "2025-03-31", 3, "2025-05-01")],
                      tag="NetIncomeLoss")])
    a = annual(f.assign(form="10-K"))
    assert a.net_income.tolist() == [10] and a.fy_end.tolist() == [pd.Timestamp("2024-12-31")]


def test_quarterly_includes_per_share_eps():
    q = quarterly(_f([("2026-04-01", "2026-06-30", 1.25, "2026-08-01")], tag="EarningsPerShareDiluted"))
    assert q.eps_dil.iloc[0] == 1.25


def test_eps_falls_back_to_net_income_over_diluted_shares_without_differencing():   # BAM: EPS 태그 없음
    ni = _f([("2026-01-01", "2026-03-31", 100, "2026-05-01"), ("2026-01-01", "2026-06-30", 300, "2026-08-01")],
            tag="NetIncomeLoss")
    sh = _f([("2026-01-01", "2026-03-31", 50, "2026-05-01"), ("2026-01-01", "2026-06-30", 45, "2026-08-01")],
            tag="WeightedAverageNumberOfDilutedSharesOutstanding")
    q = quarterly(pd.concat([ni, sh]))
    assert q.eps_dil.iloc[0] == 2.0 and np.isnan(q.eps_dil.iloc[1])   # 6M 평균 주식수 45 − 50 같은 차분을 하지 않는다


def test_ocf_continuing_operations_tag():   # MUR
    q = quarterly(_f([("2026-04-01", "2026-06-30", 7, "2026-08-01")],
                     tag="NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"))
    assert q.ocf.iloc[0] == 7


def test_annual_only_filer_gets_fy_values_spread_over_quarters():   # 외국 20-F: 연간만 → TTM = 회계연도
    rows = [("2024-01-01", "2024-12-31", 400, "2025-03-01"), ("2025-01-01", "2025-12-31", 480, "2026-03-01")]
    f = pd.concat([_f(rows, tag="Revenue"), _f([(s, e, v / 10, fd) for s, e, v, fd in rows], tag="ProfitLoss")]).assign(form="20-F")
    q = quarterly(f)
    assert q.annual_basis.all() and len(q) == 8 and q.end.max() == pd.Timestamp("2025-12-31")
    assert q.revenue.iloc[-4:].sum() == 480 and q.net_income.iloc[-4:].sum() == 48


def test_continuing_operations_income_excludes_discontinued():   # ZD: 사업 매각 이익(중단영업)은 빼고
    one = lambda v, tag: _f([("2026-04-01", "2026-06-30", v, "2026-08-01")], tag=tag)
    q = quarterly(pd.concat([one(624, "NetIncomeLoss"), one(629, "IncomeLossFromDiscontinuedOperationsNetOfTax")]))
    assert q.net_income.iloc[0] == -5


def test_noncontrolling_interest_not_added_back():   # 계속영업이익 태그(비지배 포함)로 지배주주 순이익을 덮어쓰지 않는다
    one = lambda v, tag: _f([("2026-04-01", "2026-06-30", v, "2026-08-01")], tag=tag)
    q = quarterly(pd.concat([one(40, "NetIncomeLoss"), one(100, "IncomeLossFromContinuingOperations")]))
    assert q.net_income.iloc[0] == 40


def test_annual_subtracts_discontinued_operations():
    f = pd.concat([_f([("2024-01-01", "2024-12-31", 100, "2025-02-01")], tag="NetIncomeLoss"),
                   _f([("2024-01-01", "2024-12-31", 30, "2025-02-01")], tag="IncomeLossFromDiscontinuedOperationsNetOfTax")])
    assert annual(f.assign(form="10-K")).net_income.iloc[0] == 70


def test_annual_has_cashflow_columns():
    f = pd.concat([_f([("2024-01-01", "2024-12-31", 100, "2025-02-01")], tag="NetCashProvidedByUsedInOperatingActivities"),
                   _f([("2024-01-01", "2024-12-31", 30, "2025-02-01")], tag="PaymentsToAcquirePropertyPlantAndEquipment"),
                   _f([("2024-01-01", "2024-12-31", 200, "2025-02-01")], tag="Revenues"),
                   _f([("2024-01-01", "2024-12-31", 120, "2025-02-01")], tag="CostOfRevenue")])
    a = annual(f.assign(form="10-K"))
    assert a.ocf.iloc[0] == 100 and a.capex.iloc[0] == 30 and a.gross_profit.iloc[0] == 80
    assert {"sbc", "rnd", "int_exp", "pretax", "wsh_dil"} <= set(a.columns)


def test_attach_balance_nearest_within_tolerance():
    ann = pd.DataFrame({"cik": [1, 1], "fy_end": pd.to_datetime(["2024-12-31", "2023-12-31"])})
    bal = pd.DataFrame({"cik": [1, 1], "end": pd.to_datetime(["2025-01-20", "2023-09-30"]), "equity": [50.0, 40.0],
                        "lt_debt": [10.0, np.nan], "st_debt": [5.0, np.nan], "debt_alt": [np.nan, 7.0],
                        "cash": [3.0, 1.0], "st_inv": [np.nan, 2.0]})
    out = attach_balance(ann, bal).set_index("fy_end")
    assert out.loc["2024-12-31", "equity"] == 50 and out.loc["2024-12-31", "debt"] == 15 and out.loc["2024-12-31", "cash"] == 3
    assert np.isnan(out.loc["2023-12-31", "equity"])   # 92일 차이 → 결측
    assert "assets" in out.columns


def test_split_adjust_facts_only_pre_split_filings():   # 분할(2024-06-10, 10:1) 전에 끝나고 전에 공시된 값만
    from fundamentals import split_adjust_facts
    f = pd.DataFrame([
        {"cik": 1, "tag": "EarningsPerShareDiluted", "start": pd.Timestamp("2023-01-01"), "end": pd.Timestamp("2023-12-31"), "val": 10.0, "filed": pd.Timestamp("2024-02-20"), "form": "10-K"},
        {"cik": 1, "tag": "EarningsPerShareDiluted", "start": pd.Timestamp("2023-01-01"), "end": pd.Timestamp("2023-12-31"), "val": 1.0, "filed": pd.Timestamp("2025-02-20"), "form": "10-K"},
        {"cik": 1, "tag": "WeightedAverageNumberOfDilutedSharesOutstanding", "start": pd.Timestamp("2023-01-01"), "end": pd.Timestamp("2023-12-31"), "val": 100.0, "filed": pd.Timestamp("2024-02-20"), "form": "10-K"},
        {"cik": 1, "tag": "NetIncomeLoss", "start": pd.Timestamp("2023-01-01"), "end": pd.Timestamp("2023-12-31"), "val": 1000.0, "filed": pd.Timestamp("2024-02-20"), "form": "10-K"},
        {"cik": 2, "tag": "EarningsPerShareDiluted", "start": pd.Timestamp("2023-01-01"), "end": pd.Timestamp("2023-12-31"), "val": 5.0, "filed": pd.Timestamp("2024-02-20"), "form": "10-K"},
    ])
    ev = pd.DataFrame({"cik": [1], "date": [pd.Timestamp("2024-06-10")], "ratio": [10.0]})
    out = split_adjust_facts(f, ev)
    assert out.val.tolist() == [1.0, 1.0, 1000.0, 1000.0, 5.0]



def test_annual_ignores_trailing_twelve_months_from_10q():   # AMZN: 10-Q 의 최근 12개월 순이익이 FY 로 섞이면 안 된다
    f = pd.concat([_f([("2024-01-01", "2024-12-31", 10, "2025-02-01")], tag="NetIncomeLoss").assign(form="10-K"),
                   _f([("2024-04-01", "2025-03-31", 12, "2025-05-01")], tag="NetIncomeLoss").assign(form="10-Q")])
    a = annual(f)
    assert a.fy_end.tolist() == [pd.Timestamp("2024-12-31")]



def test_annual_does_not_guess_splits_from_share_jumps():   # IPO 해(부분 연도 가중평균) 주식 수 2배를 분할로 보지 않는다
    f = pd.concat([_f([("2020-01-01", "2020-12-31", 1.0, "2021-02-01"), ("2021-01-01", "2021-12-31", 1.2, "2022-02-01")],
                      tag="EarningsPerShareDiluted"),
                   _f([("2020-01-01", "2020-12-31", 50, "2021-02-01"), ("2021-01-01", "2021-12-31", 100, "2022-02-01")],
                      tag="WeightedAverageNumberOfDilutedSharesOutstanding"),
                   _f([("2020-01-01", "2020-12-31", 100, "2021-02-01"), ("2021-01-01", "2021-12-31", 140, "2022-02-01")],
                      tag="Revenues")]).assign(form="10-K")
    assert annual(f).eps_dil.tolist() == [1.0, 1.2]


def test_attach_balance_equity_falls_back_to_total_minus_nci():   # AVGO: 지배 자본 태그 없이 비지배 포함 자본만
    ann = pd.DataFrame({"cik": [1], "fy_end": pd.to_datetime(["2024-12-31"])})
    bal = pd.DataFrame({"cik": [1], "end": pd.to_datetime(["2024-12-31"]), "equity": [np.nan], "equity_total": [500.0],
                        "nci": [20.0]})
    assert attach_balance(ann, bal).equity.iloc[0] == 480


def test_restaurant_revenue_tag_counts_as_revenue():   # CMG 2016 이전
    f = _f([("2015-01-01", "2015-12-31", 4501, "2016-02-01")], tag="FoodAndBeverageRevenue").assign(form="10-K")
    assert annual(f).revenue.iloc[0] == 4501
