import json

import numpy as np
import pandas as pd

from update import _as_of, _clean


def test_clean_makes_strict_json():
    x = {"a": np.nan, "b": pd.NA, "c": np.float64(1.5), "d": np.int64(3), "e": np.bool_(True),
         "f": [np.inf, pd.Timestamp("2026-06-30")], "g": None, 7: "k"}
    s = json.dumps(_clean(x), allow_nan=False)
    assert json.loads(s) == {"a": None, "b": None, "c": 1.5, "d": 3, "e": True,
                             "f": [None, "2026-06-30"], "g": None, "7": "k"}


def test_as_of_is_mode_of_fresh_last_end_plus_max():
    snap = pd.DataFrame({"last_end": pd.to_datetime(["2026-06-30", "2026-06-30", "2026-09-30", "2026-12-31"]),
                         "stale": [False, False, False, True]})
    assert _as_of(snap) == {"data_as_of": pd.Timestamp("2026-06-30"),
                            "latest_quarter_end_max": pd.Timestamp("2026-09-30")}


def _m(**rows):
    from metrics import COLUMNS
    return pd.DataFrame([{**{c: np.nan for c in COLUMNS}, "universe": True, "is_tech": False, "name": "x", "sic": 3711,
                          "sic_desc": "", "close": 10.0, "chg_1d": 0.01, "mcap": 1e9, "div_spike": False, **v}
                         for v in rows.values()], index=pd.Index(list(rows), name="ticker"))


def test_site_json_is_strict_json():
    from strategies import by_id
    from update import build_site
    m = _m(A=dict(div_yield=0.05, per=10.0, pbr=1.0, debt_ratio=0.5, op_cagr5_fy=0.05, roe=np.inf))
    s = json.dumps(_clean(build_site(m, {}, {"t": pd.Timestamp("2026-11-26")}, [by_id("div_high")])), allow_nan=False)
    assert '"t": "2026-11-26"' in s



def test_offline_cache_missing_new_columns(tmp_path, monkeypatch):
    import update, prices
    old = pd.DataFrame({"close": [10.0], "dollar_volume_20d": [1e7]}, index=pd.Index(["A"], name="ticker"))
    old.to_parquet(tmp_path / "px.parquet")
    for n in ("close_m", "div_m"):
        pd.DataFrame({"A": [1.0]}).to_parquet(tmp_path / f"{n}.parquet")
    monkeypatch.setattr(update, "PRICE_CACHE", tmp_path)
    px, _, _, spl = update._prices(["A"], None, None, None, offline=True)
    assert set(prices.COLS) <= set(px.columns) and px.ret_3m.isna().all() and px.at["A", "close"] == 10.0 and spl.empty



def _buffett_row(**kw):
    from strategies import by_id
    b = by_id("buffett")
    return {**{f.metric: 1.0 for f in b.factors}, "is_fin": False, "equity_pos10": True, "loss_n10": 0, "ebit": 1e9, "fcf": 1e8, "eps_down_n10": 0, "roic_low_n10": 0,
            "accrual_flag": False, **kw}


def test_site_entry_has_ranked_factors_counts():
    from strategies import by_id
    from update import build_site
    m = _m(A=_buffett_row(roic_med10=0.3), B=_buffett_row(roic_med10=0.2), F=_buffett_row(is_fin=True))
    site = build_site(m, {}, {"spy_regime": "상승장"}, [by_id("buffett")])
    e = site["strategies"]["buffett"]
    assert {"ranked", "factors", "n_pass", "n_scored", "n_insufficient", "weights_note"} <= set(e)
    assert e["weights_note"] == "[설계값 · 백테스트 미검증]" and e["n_pass"] == 2 and e["n_scored"] == 2
    assert [r["rank"] for r in e["ranked"]] == [1, 2] and e["rows"] == ["A", "B"] == [r["t"] for r in e["ranked"]]
    assert e["factors"][0] == {"metric": "roic_med10", "label": "ROIC 10년 중앙값", "weight": 20, "higher_better": True,
                               "sector_neutral": False}
    assert site["stocks"]["A"]["passes"] == ["buffett"] and "roic_med10" in site["stocks"]["A"]["m"]
    assert "F" not in site["stocks"] and site["meta"]["spy_regime"] == "상승장"
    assert json.dumps(_clean(site), allow_nan=False)


def test_site_magic_still_ranked():
    from quant import QUANT
    from update import build_site
    m = _m(A=dict(ey_ev=0.2, roc_magic=0.5, is_fin=False, is_util=False, op_pos2=True),
           B=dict(ey_ev=0.1, roc_magic=0.1, is_fin=False, is_util=False, op_pos2=True))
    e = build_site(m, {}, {}, QUANT)["strategies"]["magic"]
    assert e["rows"] == ["A", "B"] and [r["rank"] for r in e["ranked"]] == [1, 2]



def test_foreign_annual_basis_skips_split_events():
    from update import _split_events_for
    ev = pd.DataFrame({"cik": [1, 2], "date": pd.to_datetime(["2024-01-01", "2024-01-01"]), "ratio": [2.0, 5.0]})
    assert _split_events_for(ev, foreign={2}).cik.tolist() == [1]


def test_spy_regime_offline_uses_cached_value(tmp_path, monkeypatch):
    import update
    monkeypatch.setattr(update, "PRICE_CACHE", tmp_path)
    assert update._spy_regime(True) == "알 수 없음"
    (tmp_path / "spy_regime.txt").write_text("조정장", encoding="utf-8")
    assert update._spy_regime(True) == "조정장"



def test_as_of_with_offline_is_rejected():   # 과거 기준일 재현에 현재 주가 캐시가 섞이지 않게
    import pytest as _pt
    import update
    with _pt.raises(SystemExit):
        update._prices([], None, None, pd.Timestamp("2024-06-30"), offline=True)


def test_site_entry_exports_sector_cap():
    from strategies import by_id
    from update import build_site
    m = _m(A=_buffett_row())
    e = build_site(m, {}, {}, [by_id("buffett"), by_id("sacerdote")])["strategies"]
    assert e["buffett"]["sector_cap"] == 0.3 and e["sacerdote"]["sector_cap"] is None
