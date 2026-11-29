import numpy as np
import pandas as pd

import prices
from prices import summarize
import pytest


def test_summarize_last_close_and_20d_dollar_volume():
    idx = pd.date_range("2026-09-01", periods=25, freq="B")
    close = pd.DataFrame({"AAA": np.arange(1.0, 26.0), "BBB": [10.0] * 24 + [np.nan], "DEAD": np.nan}, index=idx)
    vol = pd.DataFrame({"AAA": 100.0, "BBB": 1000.0, "DEAD": np.nan}, index=idx)
    s = summarize(close, vol)
    assert s.loc["AAA", "close"] == 25
    assert s.loc["AAA", "dollar_volume_20d"] == np.mean(np.arange(6.0, 26.0)) * 100
    assert s.loc["BBB", "close"] == 10                    # 마지막 날 결측이면 직전 값
    assert np.isnan(s.loc["DEAD", "close"])
    assert s.index.name == "ticker"


def test_summarize_empty_frame_gives_nan_rows():
    empty = pd.DataFrame(columns=["DEAD1", "DEAD2"], index=pd.DatetimeIndex([]))
    s = summarize(empty, empty.copy())
    assert list(s.index) == ["DEAD1", "DEAD2"]
    assert s.index.name == "ticker"
    assert s.isna().all().all()


def test_fetch_as_of_asks_for_history_up_to_that_day(monkeypatch):
    seen = {}

    def fake(tickers, **kw):
        seen.clear()
        seen.update(kw)
        idx = pd.date_range("2026-09-01", periods=3, freq="B")
        return {"Close": pd.DataFrame({"AAA": [1.0, 2, 3]}, index=idx), "Volume": pd.DataFrame({"AAA": 10.0}, index=idx)}
    monkeypatch.setattr(prices.yf, "download", fake)
    monkeypatch.setattr(prices.time, "sleep", lambda s: None)
    assert prices.fetch(["AAA"], end=pd.Timestamp("2026-10-05")).loc["AAA", "close"] == 3
    assert seen["actions"] and seen["start"] < pd.Timestamp("2026-09-01") and "period" not in seen and "end" not in seen
    prices.fetch(["AAA"])
    assert seen["period"] == "2y"


def test_fetch_as_of_undoes_later_splits(monkeypatch):   # 기준일 뒤 10:1 분할 → 야후 과거 종가가 1/10 로 조정돼 있다
    idx = pd.date_range("2026-10-01", periods=6, freq="B")
    data = {"Close": pd.DataFrame({"AAA": [10.0, 10, 10, 10, 10, 10]}, index=idx),
            "Volume": pd.DataFrame({"AAA": [1000.0] * 6}, index=idx),
            "Stock Splits": pd.DataFrame({"AAA": [0.0, 0, 0, 0, 10, 0]}, index=idx)}
    monkeypatch.setattr(prices.yf, "download", lambda tickers, **kw: data)
    monkeypatch.setattr(prices.time, "sleep", lambda s: None)
    out = prices.fetch(["AAA"], end=idx[2])
    assert out.loc["AAA", "close"] == 100 and out.loc["AAA", "dollar_volume_20d"] == 10000


def test_summarize_price_position_and_6m_return():
    idx = pd.date_range("2025-01-01", periods=130, freq="B")
    close = pd.DataFrame({"UP": np.r_[np.full(4, 10.0), np.full(126, 20.0)], "NEW": np.r_[np.full(120, np.nan), np.full(10, 5.0)]},
                         index=idx)
    close.iloc[60, 0] = 40.0                                        # 중간 고점
    s = summarize(close, close * 0 + 100)
    assert s.loc["UP", "pos_52w"] == -0.5 and s.loc["UP", "ret_6m"] == 1.0   # 126거래일 전 10 → 20
    assert np.isnan(s.loc["NEW", "ret_6m"]) and s.loc["NEW", "pos_52w"] == 0   # 상장 6개월 미만


def test_summarize_52w_uses_last_252_rows_and_12_1_momentum():
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    c = pd.DataFrame({"A": np.r_[np.full(10, 50.0), np.full(290, 10.0)]}, index=idx)
    c.iloc[-22, 0] = 12.0
    s = summarize(c, c * 0 + 100)
    assert s.loc["A", "high52_ratio"] == pytest.approx(10 / 12)                 # 300행 전 50 은 무시
    assert s.loc["A", "ret_12_1"] == pytest.approx(12 / 10 - 1)
    assert s.loc["A", "chg_1d"] == 0


def test_monthly_chunk_failure_gives_nan_rows(monkeypatch):
    monkeypatch.setattr(prices.yf, "download", lambda tickers, **kw: {"Close": pd.DataFrame(), "Dividends": pd.DataFrame()})
    monkeypatch.setattr(prices.time, "sleep", lambda s: None)
    c, d, sp = prices.fetch_monthly(["X", "Y"])
    assert list(c.columns) == ["X", "Y"] and c.isna().all().all() and list(sp.columns) == ["X", "Y"]


def test_summarize_dividends_trailing_365_days_from_daily_dates():   # KO: 월 단위 12칸이면 경계의 지급 1회를 놓친다
    idx = pd.date_range("2025-11-20", "2026-11-26", freq="B")
    c = pd.DataFrame({"KO": 50.0}, index=idx)
    d = pd.DataFrame({"KO": 0.0}, index=idx)
    for day in ("2025-11-28", "2026-03-13", "2026-06-12", "2026-09-15"):
        d.loc[pd.Timestamp(day), "KO"] = 0.51
    s = summarize(c, c * 0 + 100, d)
    assert s.loc["KO", "div_ttm"] == pytest.approx(2.04)


def test_fetch_as_of_undoes_later_splits_for_dividends_too(monkeypatch):
    idx = pd.date_range("2026-10-01", periods=6, freq="B")
    data = {"Close": pd.DataFrame({"AAA": [10.0] * 6}, index=idx), "Volume": pd.DataFrame({"AAA": [1000.0] * 6}, index=idx),
            "Dividends": pd.DataFrame({"AAA": [0.0, 0.1, 0, 0, 0, 0]}, index=idx),
            "Stock Splits": pd.DataFrame({"AAA": [0.0, 0, 0, 0, 10, 0]}, index=idx)}
    monkeypatch.setattr(prices.yf, "download", lambda tickers, **kw: data)
    monkeypatch.setattr(prices.time, "sleep", lambda s: None)
    out = prices.fetch(["AAA"], end=idx[2])
    assert out.loc["AAA", "div_ttm"] == pytest.approx(1.0) and out.loc["AAA", "close"] == 100


def test_k_ratio_rewards_steady_trend():
    from prices import k_ratio
    idx = pd.bdate_range("2025-01-01", periods=300)
    steady = pd.Series(np.exp(np.linspace(0, 0.3, 300)) * (1 + 0.001 * np.sin(np.arange(300))), index=idx)
    noisy = pd.Series(np.exp(np.linspace(0, 0.3, 300)) * (1 + 0.05 * np.sin(np.arange(300))), index=idx)
    assert k_ratio(steady) > k_ratio(noisy) > 0 and np.isnan(k_ratio(steady.iloc[:150]))


def test_fcf_ttm_sums_four_quarters_else_annual():
    from prices import _fcf_ttm
    today = pd.Timestamp("2026-11-20")
    qd = pd.to_datetime(["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31"])
    q = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=["Free Cash Flow"], columns=qd)
    a = pd.DataFrame([[9.0]], index=["Free Cash Flow"], columns=pd.to_datetime(["2025-12-31"]))
    assert _fcf_ttm(q, a, today) == 10 and _fcf_ttm(q.iloc[:, :3], a, today) == 9
    assert np.isnan(_fcf_ttm(pd.DataFrame(), a, pd.Timestamp("2027-06-01")))


def test_fy_dividends_counts_consecutive_paying_years_and_fy_end_yield():   # 동결·삭감해도 지급했으면 연속 지급 연수에 포함
    from prices import fy_dividends
    idx = pd.date_range("2019-01-01", "2025-12-01", freq="MS")
    close = pd.DataFrame({"A": 50.0, "B": 50.0}, index=idx)
    div = pd.DataFrame({"A": 0.0, "B": 0.0}, index=idx)
    div.loc[div.index.month == 3, "A"] = [1.0, 1.0, 1.0, 1.2, 0.8, 1.0, 1.25]   # 2019~2025, 삭감 있음
    div.loc[(div.index.month == 3) & (div.index.year >= 2024), "B"] = 1.0
    out = fy_dividends(close, div, pd.Series({"A": pd.Timestamp("2025-12-31"), "B": pd.Timestamp("2025-12-31")}))
    assert out.loc["A", "dps_fy"] == 1.25 and out.loc["A", "div_yield"] == pytest.approx(0.025)
    assert out.loc["A", "div_growth_years"] == 7 and out.loc["B", "div_growth_years"] == 2



def test_summarize_new_return_and_volume_columns():
    from prices import summarize
    idx = pd.bdate_range("2024-01-01", periods=300)
    close = pd.DataFrame({"A": np.linspace(100, 199.0, 300)}, index=idx)
    vol = pd.DataFrame({"A": [100.0, 50.0] * 150}, index=idx)
    out = summarize(close, vol)
    assert out.at["A", "ret_3m"] == pytest.approx(close.A.iloc[-1] / close.A.iloc[-64] - 1)
    assert out.at["A", "ret_12m"] == pytest.approx(close.A.iloc[-1] / close.A.iloc[-253] - 1)
    assert out.at["A", "ret_6_1"] == pytest.approx(close.A.iloc[-22] / close.A.iloc[-127] - 1)
    assert np.isnan(out.at["A", "updown_vol_50"]) and out.at["A", "vol_1y"] > 0   # 하락일 없음


def test_fy_dividends_long_history_columns():
    from prices import fy_dividends
    idx = pd.date_range("2011-01-31", "2025-12-31", freq="ME")
    close = pd.DataFrame({"A": 100.0}, index=idx)
    div = pd.DataFrame({"A": 0.0}, index=idx)
    for y in range(2011, 2026):
        div.loc[pd.Timestamp(f"{y}-12-31"), "A"] = 1.0 + 0.1 * (y - 2011)
    out = fy_dividends(close, div, pd.Series({"A": pd.Timestamp("2025-12-31")}))
    assert out.at["A", "div_years"] == 15 and out.at["A", "raises12"] == 12 and out.at["A", "no_cut5"]
    assert out.at["A", "yield_max10"] == pytest.approx(0.024) and out.at["A", "yield_min10"] == pytest.approx(0.015)
    assert out.at["A", "dps_cagr5"] == pytest.approx((2.4 / 1.9) ** 0.2 - 1) and out.at["A", "dps_ols5"] > 0


def test_ret_months_and_spy_regime():
    from prices import ret_months, spy_regime
    cm = pd.DataFrame({"A": np.arange(1.0, 41.0)}, index=pd.date_range("2022-01-31", periods=40, freq="ME"))
    assert ret_months(cm, 36).at["A"] == pytest.approx(40 / 4 - 1)
    up = pd.Series(np.linspace(100, 200, 250))
    assert spy_regime(up) == "상승장" and spy_regime(up[::-1].reset_index(drop=True)) == "조정장"
    assert spy_regime(up.iloc[:100]) == "알 수 없음"



def test_split_events_long_format():
    from prices import split_events
    idx = pd.date_range("2020-01-01", periods=4, freq="MS")
    sp = pd.DataFrame({"A": [0.0, 4.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0, np.nan]}, index=idx)
    ev = split_events(sp)
    assert ev.to_dict("records") == [{"ticker": "A", "date": pd.Timestamp("2020-02-01"), "ratio": 4.0}]
