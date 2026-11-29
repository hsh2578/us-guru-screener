import numpy as np
import pandas as pd

from screens import CONFIG, checks, grade, part1, part2

COMMON = dict(stale=False, last_end=pd.Timestamp("2026-09-30"), market_cap=2e9, dollar_volume_20d=10e6, sic=7372,
              rev_cagr_years=3)
P1 = dict(COMMON, op_income_q=25e6, ebitda_q=30e6, turn_op="YoY", turn_ebitda="", rev_cagr=0.12, rev_yoy_ttm=0.05,
          crypto_gl_q=np.nan, loss_q_8=5)
P2 = dict(COMMON, rev_yoy_q=0.30, op_income_q=-5e6, op_ex_q=-5e6, op_ex_y1=-10e6, op_ttm=-30e6, op_margin_q=-0.05,
          op_margin_y1=-0.12, ni_ttm=-1e6, ni_2q_pos=False, adj_op_margin_q=0.02, adj_op_margin_y1=-0.01,
          adj_ebitda_q=3e6, breakeven_margin_q=4.0, breakeven_q=9.0)


def _df(base, **over):
    rows = [{**P1, **P2, **base, "ticker": t, **o} for t, o in over.items()]
    return pd.DataFrame(rows).astype({"sic": "Int64"})


def test_part1_needs_turnaround_on_the_metric_that_clears_20m():
    df = _df(P1, OK={}, EBI={"op_income_q": 5e6, "ebitda_q": 21e6, "turn_op": "", "turn_ebitda": "YoY"},
             NOTURN={"turn_op": ""},                                            # 원래 흑자 기업
             WRONG={"turn_op": "", "ebitda_q": 10e6, "turn_ebitda": "YoY"},     # 흑전한 지표는 $20M 미만
             SEASON={"turn_op": "QoQ"},                                         # 전분기 대비 흑전만 — 계절성일 수 있다
             BOTH={"turn_op": "QoQ/TTM"}, COIN={"crypto_gl_q": 20e6}, SMALLCOIN={"crypto_gl_q": 5e6},
             ZEROCOIN={"op_income_q": 0.0, "ebitda_q": 21e6, "turn_op": "", "turn_ebitda": "YoY", "crypto_gl_q": 0.0},
             SMALL={"op_income_q": 5e6, "ebitda_q": 6e6},
             SLOW={"rev_cagr": 0.05}, SHRINK={"rev_yoy_ttm": -0.01},
             BIG={"market_cap": 50e9}, NOPX={"market_cap": np.nan}, BIO={"sic": 2834},
             OLD={"stale": True}, NOSIC={"sic": pd.NA})
    res, funnel = part1(df)
    assert sorted(res.ticker) == ["BOTH", "EBI", "NOSIC", "OK", "SMALLCOIN", "ZEROCOIN"]   # 코인 손익 0 은 제외 사유가 아니다
    # 17 → 최신 공시 16(OLD) → 흑전 신호 12(NOTURN, WRONG, SMALL, SEASON) → 성장성 10(SLOW, SHRINK)
    # → 시총·유동성 8(BIG, NOPX) → 바이오·코인 제외 6(BIO, COIN)
    assert [n for _, n in funnel] == [17, 16, 12, 10, 8, 6]
    assert part1(df, {**CONFIG, "p1_turn_types": []})[0].empty                  # 흑전 유형을 비우면 아무것도 통과 못 한다
    assert [n for n, _ in funnel][0] == "전체"
    video = {**CONFIG, "p1_turn_types": ["QoQ", "YoY", "TTM"]}             # 영상 원래 조건
    assert "SEASON" in set(part1(df, video)[0].ticker)


def test_part2_follows_video_stages():
    fails = dict(
        FIN={"sic": 6770}, REIT={"sic": 6798},
        LOWYOY={"rev_yoy_q": 0.19}, THIN={"dollar_volume_20d": 3e6}, TINY={"market_cap": 1e8},
        PROFIT={"op_income_q": 5e6}, TTMPOS={"op_ttm": 1e6}, WIDER={"op_ex_y1": -3e6},
        MARGINDOWN={"op_margin_y1": -0.01}, NIPOS={"ni_ttm": 1e6}, NI2Q={"ni_2q_pos": True},
        FAT={"adj_op_margin_q": 0.20}, NOEBITDA={"adj_ebitda_q": -1e6}, BIO={"sic": 2836},
        NOUP={"adj_op_margin_y1": 0.05},
        FAR={"breakeven_margin_q": 8.5}, NOFIT={"breakeven_margin_q": np.nan}, OLD={"stale": True})
    passes = dict(OK={}, HUGE={"market_cap": 50e9}, NONI={"ni_ttm": np.nan}, IPO={"op_ttm": np.nan},
                  AMOUNTFAR={"breakeven_q": 15.0})                     # 금액 기준 추정은 표시용, 필터는 이익률 기준
    res, funnel = part2(_df(P2, **passes, **fails))
    assert sorted(res.ticker) == sorted(passes)            # 시총 상한 없음, 순이익·TTM 결측은 탈락 아님
    # 23 → 최신 22 → 금융 제외 20 → 시총·거래대금·YoY 17 → 펀더멘탈 8 → 수익성 개선 5
    assert [n for _, n in funnel] == [23, 22, 20, 17, 8, 5]


def test_part2_compares_years_without_one_off_charges():   # FIG: 전년 동기 상장 비용 때문에 GAAP 으로는 '적자 축소'
    df = _df(P2, IPO={"op_ex_q": -120e6, "op_ex_y1": -110e6})
    assert part2(df)[0].empty


def test_each_part2_failure_fails_alone():
    assert part2(_df(P2, OK={}))[0].ticker.tolist() == ["OK"]
    for k, v in {"sic": 6021, "rev_yoy_q": 0.1, "op_ttm": 1.0, "adj_op_margin_q": 0.16, "breakeven_margin_q": 8.1}.items():
        assert part2(_df(P2, X={k: v}))[0].empty, k
    assert not part2(_df(P2, X={"breakeven_margin_q": 8.0}))[0].empty


def test_checks_match_the_funnel():   # 상세 표와 깔때기가 같은 조건 목록에서 나온다 — 어긋날 수 없게
    for part, base, fn in ((1, P1, part1), (2, P2, part2)):
        df = _df(base, OK={}, NA={"sic": pd.NA}, BAD={"stale": True, "market_cap": 1e8})
        kept = set(fn(df)[0].ticker)
        for _, r in df.iterrows():
            c = checks(r, part)
            assert {"name", "value", "condition", "pass"} <= set(c[0])
            assert all(isinstance(x["pass"], bool) for x in c)
            assert all(x["pass"] for x in c) == (r.ticker in kept), (part, r.ticker)
    c = {x["name"]: x for x in checks(_df(P2, X={"breakeven_margin_q": 12.0, "sic": 6770}).iloc[0], 2)}
    assert not c["추정 흑전까지(분기, 이익률 기준)"]["pass"] and not c["SIC (금융·리츠·스팩)"]["pass"]
    c = {x["name"]: x for x in checks(_df(P1, X={"turn_op": "", "crypto_gl_q": 20e6}).iloc[0], 1)}
    assert not c["흑전 유형"]["pass"] and not c["코인 평가손익"]["pass"] and c["직전 8분기 중 적자 횟수"]["pass"]
    assert CONFIG["mcap_min"] == 500e6 and CONFIG["p2_breakeven_max_q"] == 8


CLEAN = {"acq_3y": 0.0, "rev_ttm": 100.0, "sic": 7372}   # 인수·경기민감 아님


def test_grade_marks_confirmed_turnarounds_and_says_why_not():
    df = pd.DataFrame({"loss_q_8": [5, 3, 5, 5, 2], "profit_run": [2, 2, 1, 2, 1],
                       "ocf_ttm": [10.0, 10.0, 10.0, np.nan, -1.0], **CLEAN})
    assert grade(df).tolist() == ["확인", "관찰 (적자 이력 짧음)", "관찰 (흑자 1분기뿐)", "관찰 (현금흐름 적자)",
                                  "관찰 (적자 이력 짧음 · 흑자 1분기뿐 · 현금흐름 적자)"]


def test_part2_grade_flags_heavy_sbc_and_cash_burn():
    df = pd.DataFrame({"sbc_ratio": [0.14, 0.30, 0.05, np.nan], "ocf_ttm": [10.0, 10.0, -1.0, 10.0], **CLEAN})
    assert grade(df, 2).tolist() == ["확인", "관찰 (주식보상 과다)", "관찰 (현금흐름 적자)", "확인"]   # SBC 미보고는 과다 아님


def test_grade_flags_acquired_growth_and_commodity_cycles():   # QXO·CMCO(인수), PTEN·TALO·ACDC(유가)
    df = pd.DataFrame({"loss_q_8": 5, "profit_run": 2, "ocf_ttm": 10.0, "sbc_ratio": 0.05,
                       "acq_3y": [30.0, 10.0, 0.0, 0.0, 0.0], "rev_ttm": 100.0, "sic": [7372, 7372, 1311, 3312, pd.NA]})
    assert grade(df).tolist() == ["관찰 (인수 성장)", "확인", "관찰 (원자재 경기민감)", "관찰 (원자재 경기민감)", "확인"]
    assert grade(df, 2).tolist()[0] == "관찰 (인수 성장)"
