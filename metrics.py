"""종목별 지표 표 (SEC 재무 + 야후 주가).
- 손익·현금흐름은 최근 4분기 합(TTM), 재무상태표는 최신 분기말, 밸류에이션은 현재가 기준
- 자본잠식이면 PBR·ROE 는 음수 그대로. 성장률은 TTM 전년 대비('QoQ' 는 직전 분기 대비)
- 10년 이력 지표는 연간 보고서(10-K·20-F) 값, 배당은 회계연도 기준
점수 전략은 *_now(시가총액 ÷ 순이익 등), 10년 이력(_history), 동종·유니버스 비교(add_cross_sectional) 열을 쓴다."""
import numpy as np
import pandas as pd

from fundamentals import ago, cagr, row_ago, ttm_at

METRIC_CFG = {"stale_days": 135, "stale_days_annual": 480, "tax": 0.21, "univ_mcap_min": 300e6, "univ_dv_min": 1e6, "spac_sic": 6770,
              "tech_sic": [(3570, 3579), (3600, 3699), (7370, 7379)]}

COLUMNS = ["cik", "name", "sic", "sic_desc", "stale", "last_end", "close", "chg_1d", "mcap", "dollar_volume_20d",
           "high52_ratio", "ret_12_1", "rev_ttm", "ni_ttm", "ebit", "ebitda", "ocf_ttm", "capex_ttm", "fcf", "fcf_yield",
           "equity", "liab", "liab_cur", "assets_cur", "debt", "lt_debt", "cash", "st_inv", "ev", "per", "pbr", "psr",
           "roe", "roa", "roic", "ev_ebitda", "debt_ratio", "lt_debt_ratio", "current_ratio", "net_current_assets",
           "inv_sales", "is_tech", "universe",
           # 성장·이력·배당·순위형 입력 (Task 5)
           "eps_growth", "eps_growth_q", "eps_growth_10y", "rev_growth", "rev_cagr3", "rev_cagr5", "op_cagr5", "op_yoy",
           "eps_cagr5", "ni_cagr5", "ni_yoy", "op_margin_avg5", "gross_margin", "gm_growth", "peg",
           "profit_5y", "div_ttm", "div_yield", "div_yield_5y", "div_growth_years", "payout", "div_spike",
           "gp_assets", "cfo_assets", "ep", "bp", "sp", "cfp", "ey_ev", "roc_magic", "per_pbr", "is_fin", "is_util",
           "eps_fy", "fcf_src", "pcr", "k_ratio", "is_reit",
           "per_now", "pbr_now", "psr_now", "div_yield_now", "rev_growth_ttm", "rev_cagr5_fy",
           "op_cagr5_fy", "rnd_ratio", "dps_fy", "current_ratio_pct", "liab_ratio", "lt_liab", "annual_basis"]
COLUMNS += ["pe_avg5", "per_rel5", "ttm_src"]
COLUMNS += ["eps_yoy_q", "rev_yoy_q", "eps_accel", "rev_accel", "incr_opm", "opm_trend", "fcf_q", "sbc_ttm", "n_quarters",
            "inv_minus_rev", "net_debt", "nd_ebitda", "net_cash_mcap", "fcf_ev", "fcf_ev3", "ep3", "fcf_margin", "op_margin",
            "int_cover", "accruals", "pegy", "growth_band", "ltd_ni", "nca_ltd", "er", "rule40", "ev_s", "ev_s_g", "runway_ok",
            "shareholder_yield", "fcf_payout", "fcf_debt", "mom_12_1v", "mom_6_1v", "rs_raw", "inc_roic_x_reinv", "payout_ok",
            "is_innov", "is_tmt", "is_commodity", "is_clinical_bio", "is_mlp_bdc",
            "ret_3m", "ret_6m", "ret_9m", "ret_12m", "ret_6_1", "vol_1y", "updown_vol_50", "ret_3y",
            "sic2", "peer_n", "opm_gap", "ev_ebitda_rel", "ev_s_rel", "ret3y_rel", "gm_peer_pct", "quality_z", "rs",
            "div_yield_med", "div_yield_x", "ret12_pct", "payout_pct", "accrual_flag",
            "rev_ok_oneil", "innov_ok", "sac_profit_ok", "ind",
            "div_years", "raises12", "no_cut5", "dps_ols5", "yield_pos10", "yield_rel10", "dps_cagr5",
            "yield_min10", "yield_max10", "yield_avg10", "gm_prev", "gm_chg", "debt_equity", "ni_avg3"]   # 10년 이력 지표(HISTORY_KEYS)는 정의 뒤에 더한다
FIN_SIC = (6000, 6999)   # 금융: 매출총이익률 해당 없음


def div(a, b):
    """a / b, 분모 ≤ 0 또는 결측이면 결측."""
    return a / b if pd.notna(a) and pd.notna(b) and b > 0 else np.nan


def div_any(a, b):
    """a / b, 분모가 음수여도 계산 (자본잠식 기업의 ROE·부채비율·PBR 은 음수 그대로)."""
    return a / b if pd.notna(a) and pd.notna(b) and b != 0 else np.nan


def _nz(x):
    return 0.0 if pd.isna(x) else x


def _bal_ago(b: pd.DataFrame, years=1):
    """재무상태표 최신 행과 years 년 전 분기말(±45일) 행."""
    last = b.iloc[-1]
    d = (b.end - (last.end - pd.DateOffset(years=years))).abs()
    j = d.idxmin() if len(b) > 1 else None
    prev = b.loc[j] if j is not None and j != b.index[-1] and d[j].days <= 45 else None
    return last, prev


def _avg(last, prev, col):
    a = last[col]
    if prev is None or pd.isna(prev[col]):
        return a
    return (a + prev[col]) / 2 if pd.notna(a) else np.nan


def _ttm_years_ago(g: pd.DataFrame, col: str, i: int, years: int) -> float:
    """years 년 전 분기말(±45일)까지의 TTM."""
    target = g.end[i] - pd.DateOffset(years=years)
    j = int((g.end - target).abs().idxmin())
    return ttm_at(g, col, j) if abs((g.end[j] - target).days) <= 45 and j < i else np.nan


def _growth(now, past):
    """now / past − 1, 둘 다 > 0 일 때만. 기준이 적자면 계산하지 않는다 (적자→흑자 전환은 성장률로 보지 않음)."""
    if pd.isna(now) or pd.isna(past) or now <= 0 or past <= 0:
        return np.nan
    return now / past - 1


def cagr_any(now, past, years) -> float:
    """연평균 성장률. 기준이 적자면 (지금 − 전) / |전| 를 연율화 (적자에서 흑자로 바뀐 회사도 값을 낸다)."""
    if pd.isna(now) or pd.isna(past) or past == 0:
        return np.nan
    if past > 0 and now > 0:
        return (now / past) ** (1 / years) - 1
    r = (now - past) / abs(past)
    return (1 + r) ** (1 / years) - 1 if r > -1 else -1.0


def _annual(a: pd.DataFrame | None) -> dict:
    if a is None or a.empty:
        return {"eps_growth_10y": np.nan, "profit_5y": False, "op_margin_avg5": np.nan, "eps_fy": np.nan,
                "rev_cagr5_fy": np.nan, "op_cagr5_fy": np.nan, "ni_fy": np.nan, "da_fy": np.nan}
    a = a.sort_values("fy_end").reset_index(drop=True)
    last = a.iloc[-1]

    def years_ago(col, n):
        d = (a.fy_end - (last.fy_end - pd.DateOffset(years=n))).abs()
        j = int(d.idxmin())
        return a[col][j] if d[j].days <= 60 and j < len(a) - 1 else np.nan

    last5 = a.tail(5)
    margins = (last5.op_income / last5.revenue.where(last5.revenue > 0)).dropna()
    e10 = years_ago("eps_dil", 10)   # 10년 전이 적자여도 (지금 − 전) / |전|
    return {"eps_growth_10y": (last.eps_dil - e10) / abs(e10) if pd.notna(e10) and e10 != 0 and pd.notna(last.eps_dil) else np.nan,
            "rev_cagr5_fy": cagr_any(last.revenue, years_ago("revenue", 5), 5),
            "op_cagr5_fy": cagr_any(last.op_income, years_ago("op_income", 5), 5),
            "eps_fy": last.eps_dil, "ni_fy": last.net_income,
            "da_fy": last.da if "da" in a else np.nan,
            "profit_5y": bool(len(last5) == 5 and (last5.net_income > 0).all()),
            "op_margin_avg5": margins.mean() if len(margins) else np.nan}


HISTORY_KEYS = ["roic_med10", "roic_sd10", "roic_min10", "roic_low_n10", "roic_avg5", "roe_min10", "roe_avg10", "roe15_all10",
                "equity_pos10", "loss_n10", "profit7", "profit_streak", "eps_slope10", "eps_r2_10", "rev_slope10", "rev_r2_10",
                "rev_cagr10", "eps_cagr10", "rev_down_n10", "eps_down_n10", "rev_up_streak", "eps_up_n12", "eps_up3",
                "eps_cagr3_fy", "eps_avg3", "gm_avg10", "gm_sd10", "opm_sd5", "fcf_pos_n10", "fcf_pos5", "fcf_avg3",
                "fcf_sbc_avg3", "fcf_margin_fy", "fcf_margin_sd5", "fcf_ni3", "fcf_ps_cagr5", "inc_roic5", "reinv5",
                "shares_chg1", "shares_chg3", "evar", "rev_g_sd5", "pos_growth_ratio5", "rnd_growth", "int_exp_fy", "ocf_fy",
                "capex_fy", "sbc_fy", "fscore", "op_pos2", "ni_avg3", "roa_avg10"]


def _pos_div(a, b):
    return a / b if pd.notna(a) and pd.notna(b) and b > 0 else np.nan


def _chg(now, past):
    """now / past − 1, 둘 다 > 0 일 때만."""
    return now / past - 1 if pd.notna(now) and pd.notna(past) and now > 0 and past > 0 else np.nan


def _history(a: pd.DataFrame | None, tax: float = 0.21) -> dict:
    """연간 표(attach_balance 를 거친, 회사 하나)로 10년 이력 지표.
    셈(연도 수)은 창 전체 이력이 있어야, 분포 통계(중앙값·σ·기울기·R²)는 창의 80% 이상이면 계산한다."""
    o = {k: np.nan for k in HISTORY_KEYS}
    if a is None or a.empty:
        return o
    # 행 위치가 아니라 회계연도로 정렬: 연도 표시 = 회계연도 기간의 중간이 속한 해, 빠진 해는 빈 행
    # (회계연도 변경·결측 연도가 있으면 'n년 전'·'n년 셈'이 실제 n년이 되도록)
    a = a.sort_values("fy_end").assign(fy=lambda d: (d.fy_end - pd.Timedelta(days=182)).dt.year)
    a = a.drop_duplicates("fy", keep="last").set_index("fy")
    a = a.reindex(range(a.index.min(), a.index.max() + 1)).reset_index(drop=True)

    def col(c):
        return a[c].astype(float) if c in a else pd.Series(np.nan, index=a.index)

    rev, opi, ni, eps = col("revenue"), col("op_income"), col("net_income"), col("eps_dil")
    eq, debt, cash = col("equity"), col("debt").fillna(0), col("cash").fillna(0)
    nopat, ic = opi * (1 - tax), eq + debt - cash
    roic = nopat / ic.where(ic > 0)
    roe = ni / eq.where(eq > 0)
    fcf = (col("ocf") - col("capex").fillna(0)).where(col("ocf").notna())
    gm, opm = col("gross_profit") / rev.where(rev > 0), opi / rev.where(rev > 0)
    sh = col("wsh_dil")

    def full(s, n):          # 창 전체(마지막 n개)가 다 있어야 — 셈용
        t = s.tail(n)
        return t if len(t) == n and t.notna().all() else None

    def dist(s, n):          # 80% 이상 — 분포 통계용
        t = s.tail(n).dropna()
        return t if len(t) >= int(np.ceil(0.8 * n)) else None

    def stat(s, n, f):
        t = dist(s, n)
        return float(f(t)) if t is not None else np.nan

    def count(s, n, cond):
        t = full(s, n)
        return int(cond(t).sum()) if t is not None else np.nan

    def flag(s, n, cond):
        t = full(s, n)
        return bool(cond(t).all()) if t is not None else np.nan

    def streak(vals):
        n = 0
        for v in vals[::-1]:
            if not v:
                break
            n += 1
        return n

    def ago(s, k):
        return s.iloc[-1 - k] if len(s) > k else np.nan

    def logfit(s, n):
        t = s.tail(n)
        if len(t) < int(np.ceil(0.8 * n)) or t.isna().any() or (t <= 0).any():
            return np.nan, np.nan
        x, y = np.arange(len(t), dtype=float), np.log(t.values)
        slope = np.polyfit(x, y, 1)[0]
        r = np.corrcoef(x, y)[0, 1] if np.std(y) > 0 else 1.0
        return float(slope), float(r ** 2)

    diff_up = lambda t: t.diff().iloc[1:] > 0
    diff_dn = lambda t: t.diff().iloc[1:] < 0
    o["roic_med10"], o["roic_sd10"], o["roic_min10"] = stat(roic, 10, np.median), stat(roic, 10, np.std), stat(roic, 10, np.min)
    o["roic_low_n10"] = count(roic, 10, lambda t: t < 0.10)
    o["roic_avg5"] = stat(roic, 5, np.mean)
    o["roe_min10"], o["roe_avg10"] = stat(roe, 10, np.min), stat(roe, 10, np.mean)
    assets_y = col("assets")
    o["roa_avg10"] = stat(ni / assets_y.where(assets_y > 0), 10, np.mean)   # 금융 우량주: ROA 10년 평균
    o["roe15_all10"] = flag(roe, 10, lambda t: t >= 0.15)
    o["equity_pos10"] = flag(eq, 10, lambda t: t > 0)
    o["loss_n10"] = count(ni, 10, lambda t: t <= 0)
    o["profit7"] = flag(ni, 7, lambda t: t > 0)
    o["profit_streak"] = streak((ni > 0).values) if ni.notna().any() else np.nan
    o["eps_slope10"], o["eps_r2_10"] = logfit(eps, 10)
    o["rev_slope10"], o["rev_r2_10"] = logfit(rev, 10)
    o["rev_cagr10"], o["eps_cagr10"] = cagr(ago(rev, 0), ago(rev, 10), 10), cagr(ago(eps, 0), ago(eps, 10), 10)
    o["rev_down_n10"] = count(rev, 11, diff_dn)
    o["eps_down_n10"] = count(eps, 11, diff_dn)
    o["rev_up_streak"] = streak((rev.diff() > 0).values[1:]) if len(rev) > 1 else np.nan
    o["eps_up_n12"] = count(eps, 13, diff_up)
    o["eps_up3"] = flag(eps, 4, diff_up)
    o["eps_cagr3_fy"] = cagr(ago(eps, 0), ago(eps, 3), 3)
    n3a = full(ni, 3)
    o["ni_avg3"] = float(n3a.mean()) if n3a is not None else np.nan
    e3 = full(eps, 3)
    o["eps_avg3"] = float(e3.mean()) if e3 is not None else np.nan
    o["gm_avg10"], o["gm_sd10"] = stat(gm, 10, np.mean), stat(gm, 10, np.std)
    o["opm_sd5"] = stat(opm, 5, np.std)
    o["fcf_pos_n10"] = count(fcf, 10, lambda t: t > 0)
    o["fcf_pos5"] = flag(fcf, 5, lambda t: t > 0)
    f3 = full(fcf, 3)
    o["fcf_avg3"] = float(f3.mean()) if f3 is not None else np.nan
    o["fcf_sbc_avg3"] = float((f3 - col("sbc").fillna(0).tail(3)).mean()) if f3 is not None else np.nan
    fm = fcf / rev.where(rev > 0)
    o["fcf_margin_fy"], o["fcf_margin_sd5"] = ago(fm, 0), stat(fm, 5, np.std)
    n3 = full(ni, 3)
    o["fcf_ni3"] = _pos_div(f3.sum(), n3.sum()) if f3 is not None and n3 is not None else np.nan
    fps = fcf / sh.where(sh > 0)
    o["fcf_ps_cagr5"] = cagr(ago(fps, 0), ago(fps, 5), 5)
    o["inc_roic5"] = _pos_div(ago(nopat, 0) - ago(nopat, 5), ago(ic, 0) - ago(ic, 5))
    np5 = nopat.tail(5)
    o["reinv5"] = _pos_div(ago(ic, 0) - ago(ic, 5), np5.sum()) if len(a) > 5 and np5.notna().all() else np.nan
    o["shares_chg1"], o["shares_chg3"] = _chg(ago(sh, 0), ago(sh, 1)), _chg(ago(sh, 0), ago(sh, 3))
    d = dist(eps.diff(), 10)
    me = eps.tail(10).abs().mean()
    o["evar"] = float(d.std(ddof=0) / me) if d is not None and pd.notna(me) and me > 0 else np.nan
    o["rev_g_sd5"] = stat(rev / rev.shift(1).where(rev.shift(1) > 0) - 1, 5, np.std)
    r6 = full(rev, 6)
    o["pos_growth_ratio5"] = float(diff_up(r6).mean()) if r6 is not None else np.nan
    o["rnd_growth"] = _chg(ago(col("rnd"), 0), ago(col("rnd"), 1))
    for k, c in (("int_exp_fy", "int_exp"), ("ocf_fy", "ocf"), ("capex_fy", "capex"), ("sbc_fy", "sbc")):
        o[k] = ago(col(c), 0)
    o["op_pos2"] = flag(opi, 2, lambda t: t > 0)   # 그린버그: 직전 2년 영업적자면 턴어라운드로 보고 제외
    o["fscore"] = _fscore(ni, col("ocf"), col("assets"), col("lt_debt"), col("assets_cur"), col("liab_cur"), sh, gm, rev)
    return o


def _fscore(ni, ocf, assets, ltd, ac, lc, sh, gm, rev) -> float:
    """피오트로스키 F (최근·전년 회계연도). 장기부채 태그가 없으면 0(무차입).
    계산할 수 있는 항목이 7개 이상이면 통과 비율을 9점 만점으로 환산, 그보다 적으면 결측."""
    if len(ni) < 2:
        return np.nan
    i, j = len(ni) - 1, len(ni) - 2
    ok = lambda *v: all(pd.notna(x) for x in v)
    pa = ok(assets[i], assets[j]) and assets[i] > 0 and assets[j] > 0
    pl = ok(lc[i], lc[j]) and lc[i] > 0 and lc[j] > 0
    li, lj = (0.0 if pd.isna(ltd[i]) else ltd[i]), (0.0 if pd.isna(ltd[j]) else ltd[j])
    tests = [
        (ni[i] / assets[i] > 0) if pa and ok(ni[i]) else None,
        (ocf[i] > 0) if ok(ocf[i]) else None,
        (ni[i] / assets[i] > ni[j] / assets[j]) if pa and ok(ni[i], ni[j]) else None,
        (ocf[i] > ni[i]) if ok(ocf[i], ni[i]) else None,
        (li / assets[i] < lj / assets[j]) if pa else None,
        (ac[i] / lc[i] > ac[j] / lc[j]) if pl and ok(ac[i], ac[j]) else None,
        (sh[i] <= sh[j]) if ok(sh[i], sh[j]) else None,
        (gm[i] > gm[j]) if ok(gm[i], gm[j]) else None,
        (rev[i] / assets[i] > rev[j] / assets[j]) if pa and ok(rev[i], rev[j]) else None,
    ]
    got = [t for t in tests if t is not None]
    return float(round(sum(got) * 9 / len(got))) if len(got) >= 7 else np.nan


def pe_avg5(close_m: pd.Series, a: pd.DataFrame) -> float:
    """최근 5개 회계연도 PER 평균 (FY 말 이전 마지막 월 종가 / EPS). 적자 해는 빼고, 3개 미만이면 결측."""
    if close_m is None or a is None or a.empty:
        return np.nan
    c = close_m.dropna()
    pes = []
    for _, r in a.sort_values("fy_end").tail(5).iterrows():
        px = c[c.index <= r.fy_end]
        if pd.notna(r.eps_dil) and r.eps_dil > 0 and len(px) and (r.fy_end - px.index[-1]).days <= 40:
            pes.append(px.iloc[-1] / r.eps_dil)
    return float(np.mean(pes)) if len(pes) >= 3 else np.nan


COLUMNS += HISTORY_KEYS


def _fy_recent(a: pd.DataFrame | None, today, max_days: int = 456):
    """최근 회계연도 행 (회계연도 말이 15개월 이내일 때만) — 분기 TTM 을 못 만드는 회사의 대체값."""
    if a is None or a.empty or today is None:
        return None
    last = a.sort_values("fy_end").iloc[-1]
    return last if (today - last.fy_end).days <= max_days else None


def _company(g: pd.DataFrame, b: pd.DataFrame | None, cfg, a: pd.DataFrame | None = None, today=None) -> dict:
    g = g.reset_index(drop=True)
    i = len(g) - 1
    ab = bool(g.annual_basis.iloc[-1]) if "annual_basis" in g else False   # 연간 보고 외국 기업
    fy = _fy_recent(a, today)
    q_t = lambda col: ttm_at(g, col, i)

    # 분기 TTM, 못 만들면 최근 회계연도 값 (COST 12·16주 분기, XOM 분기 공백). 기간을 섞지 않게 —
    # 매출 TTM 이 없으면 손익·현금흐름 전부, 영업현금흐름·설비투자는 둘 중 하나라도 없으면 둘 다 회계연도 값
    all_fy = fy is not None and pd.isna(q_t("revenue")) and pd.notna(fy.get("revenue", np.nan))
    cf_fy = fy is not None and (pd.isna(q_t("ocf")) or pd.isna(q_t("capex"))) and pd.notna(fy.get("ocf", np.nan))

    def t(col):
        use_fy = all_fy or (cf_fy and col in ("ocf", "capex"))
        if use_fy:
            return fy[col] if col in fy else np.nan
        return q_t(col)
    rev, ni, ocf, capex, da = t("revenue"), t("net_income"), t("ocf"), t("capex"), t("da")
    int_recent = g.int_exp.iloc[-4:].fillna(0).abs().sum()          # 최근 4분기 이자비용 (없으면 0)
    ebit = t("op_income")
    if pd.isna(ebit):
        pt = t("pretax")
        ebit = pt + int_recent if pd.notna(pt) else np.nan
    r = {"last_end": g.end.iloc[-1], "rev_ttm": rev, "ni_ttm": ni, "ocf_ttm": ocf, "capex_ttm": capex,
         "ttm_src": "Q" if pd.notna(q_t("revenue")) else ("FY" if pd.notna(rev) else None),
         "ebit": ebit, "ebitda": ebit + da if pd.notna(ebit) and pd.notna(da) else np.nan,
         "fcf": ocf - capex if pd.notna(ocf) and pd.notna(capex) else np.nan}
    j1 = row_ago(g, i, 4)
    y1 = lambda col: ttm_at(g, col, j1) if j1 is not None else np.nan
    eps, eps1 = t("eps_dil"), y1("eps_dil")
    rev1, op, op1, ni1 = y1("revenue"), t("op_income"), y1("op_income"), y1("net_income")
    gp, gp1 = t("gross_profit"), y1("gross_profit")
    gm = div(gp, rev)
    yrs = lambda col, n: _ttm_years_ago(g, col, i, n)
    r.update({
        "eps_ttm": eps,
        # 성장률: 'EPS 성장률'·'매출 성장률' = TTM 전년 대비, 'QoQ' = 직전 분기 대비
        "eps_growth": _growth(eps, eps1),
        "eps_growth_q": np.nan if ab else _growth(g.eps_dil[i], ago(g, "eps_dil", i, 1)),
        "annual_basis": ab,
        "rev_growth": _growth(rev, rev1),
        "rev_growth_ttm": _growth(rev, rev1), "op_yoy": _growth(op, op1), "ni_yoy": _growth(ni, ni1),
        "gm_growth": _gp_growth(g, i, j1), "rnd_ratio": div(t("rnd"), rev),
        "rev_cagr3": cagr(rev, yrs("revenue", 3), 3), "rev_cagr5": cagr(rev, yrs("revenue", 5), 5),
        "op_cagr5": cagr(op, yrs("op_income", 5), 5), "ni_cagr5": cagr(ni, yrs("net_income", 5), 5),
        "eps_cagr5": cagr(eps, yrs("eps_dil", 5), 5),
        "gp_ttm": gp, "gross_margin_raw": gm, "gm_prev": div(gp1, rev1),
        # 분기 전년 동기 대비 (오닐 C·가속) — 연간 보고 외국 기업은 결측
        "eps_yoy_q": np.nan if ab else _growth(g.eps_dil[i], ago(g, "eps_dil", i, 4)),
        "rev_yoy_q": np.nan if ab else _growth(g.revenue[i], ago(g, "revenue", i, 4)),
        "eps_accel": np.nan if ab or i < 1 else _growth(g.eps_dil[i], ago(g, "eps_dil", i, 4))
        - _growth(g.eps_dil[i - 1], ago(g, "eps_dil", i - 1, 4)),
        "rev_accel": np.nan if ab or i < 1 else _growth(g.revenue[i], ago(g, "revenue", i, 4))
        - _growth(g.revenue[i - 1], ago(g, "revenue", i - 1, 4)),
        "incr_opm": (op - op1) / (rev - rev1) if pd.notna(op) and pd.notna(op1) and pd.notna(rev1) and rev - rev1 > 0 else np.nan,
        "opm_trend": div(op, rev) - div(op1, rev1),
        "fcf_q": g.ocf[i] - (0.0 if pd.isna(g.capex[i]) else g.capex[i]) if pd.notna(g.ocf[i]) else np.nan,
        "sbc_ttm": t("sbc"), "n_quarters": len(g),
    })
    if all_fy:   # 현재값이 회계연도 값이면 분기 TTM 기준 과거값과 비교할 수 없다 → 성장률 결측
        for k in ("eps_growth", "eps_growth_q", "rev_growth", "rev_growth_ttm", "op_yoy", "ni_yoy", "gm_growth", "rev_cagr3",
                  "rev_cagr5", "op_cagr5", "ni_cagr5", "eps_cagr5", "eps_yoy_q", "rev_yoy_q", "eps_accel", "rev_accel",
                  "incr_opm", "opm_trend", "gm_prev"):
            r[k] = np.nan
    if b is None or b.empty:
        return r
    last, prev = _bal_ago(b.reset_index(drop=True))
    eq = last.equity
    if pd.isna(eq) and pd.notna(last.equity_total):   # 지배 자본 태그 없이 비지배 포함 자본만 보고하는 회사 (AT&T)
        eq = last.equity_total - _nz(last.nci)
        last = last.copy()
        last["equity"] = eq
        if prev is not None and pd.isna(prev.equity) and pd.notna(prev.equity_total):
            prev = prev.copy()
            prev["equity"] = prev.equity_total - _nz(prev.nci)
    liab = last.liab if pd.notna(last.liab) else last.liab_eq - (
        last.equity_total if pd.notna(last.equity_total) else last.equity)
    lt, st = last.lt_debt, last.st_debt
    no_debt_tags = pd.isna(lt) and pd.isna(st)
    if no_debt_tags:   # 차입 태그가 없으면 은행 차입·신용한도 등(debt_alt), 그것도 없으면 0
        debt = lt = _nz(last.debt_alt) if "debt_alt" in last else 0.0
    else:
        debt = _nz(lt) + _nz(st)
    eq_avg, as_avg = _avg(last, prev, "equity"), _avg(last, prev, "assets")
    r.update({
        "equity": eq, "liab": liab, "liab_cur": last.liab_cur, "assets_cur": last.assets_cur, "assets": last.assets,
        "debt": debt, "lt_debt": lt, "cash": last.cash, "st_inv": last.st_inv, "inventory": last.inventory,
        "ppe": last.ppe, "st_debt": st, "preferred": last.preferred, "nci": last.nci,
        "roe": div_any(ni, eq_avg),   # 순이익 TTM / 평균 자본 — 자본잠식이면 음수 (MAS −351.71% 재현)
        "roa": div(ni, as_avg),
        # ROIC = 세후 EBIT / (자본 + 이자부채 − 현금) — 분모 0 이하이면 결측
        "roic": div(ebit * (1 - cfg["tax"]), eq + debt - _nz(last.cash)) if pd.notna(eq) and pd.notna(ebit) else np.nan,
        # 부채비율 = 이자부채 / 총자산, 장기부채비율 = 비유동부채 / 총자산. 총부채/자본은 liab_ratio
        "debt_ratio": div(debt, last.assets), "liab_ratio": div_any(liab, eq),
        "lt_liab": liab - last.liab_cur if pd.notna(liab) and pd.notna(last.liab_cur) else np.nan,
        "lt_debt_ratio": div(liab - last.liab_cur, last.assets) if pd.notna(liab) and pd.notna(last.liab_cur) else np.nan,
        "current_ratio": div(last.assets_cur, last.liab_cur),
        # 유동비율 % 값(×100) — 표시용
        "current_ratio_pct": div(last.assets_cur, last.liab_cur) * 100 if pd.notna(div(last.assets_cur, last.liab_cur)) else np.nan,
        "net_current_assets": last.assets_cur - last.liab_cur,
        "inv_sales": div(_nz(last.inventory), rev),
        "inv_minus_rev": (div(last.inventory, prev.inventory) - 1) - _growth(rev, rev1)
        if prev is not None and pd.notna(last.inventory) else np.nan,
        "gp_assets": div(gp, as_avg), "cfo_assets": div(ocf, as_avg),
        "roc_magic": div(ebit, max(0.0, (last.assets_cur - _nz(last.cash) - _nz(last.st_inv))
                                   - (last.liab_cur - _nz(st))) + last.ppe)
        if pd.notna(ebit) and pd.notna(last.assets_cur) and pd.notna(last.liab_cur) and pd.notna(last.ppe) else np.nan,
    })
    return r


def _gp_growth(g: pd.DataFrame, i: int, j1) -> float:
    """총이익(매출 − 매출원가)의 전년 대비 성장률 — TTM 기준. 매출원가가 없는 회사(금융)는 매출 = 총이익."""
    y = lambda col: ttm_at(g, col, j1) if j1 is not None else np.nan
    gp, gp1 = ttm_at(g, "gross_profit", i), y("gross_profit")
    if pd.isna(gp) or pd.isna(gp1):
        gp, gp1 = ttm_at(g, "revenue", i), y("revenue")
    return _growth(gp, gp1)


def add_dividend_metrics(m: pd.DataFrame) -> pd.DataFrame:
    """배당성향 = 회계연도 주당배당금 / 회계연도 EPS (배당금 ÷ 순이익). 현재가 배당수익률은 한국판 멀티팩터용."""
    m = m.copy()
    m["div_yield_now"] = m.div_ttm / m.close.where(m.close > 0)
    if "div_yield" not in m:                     # 회계연도 배당 자료(prices.fy_dividends)가 없으면 최근 12개월로
        m["div_yield"] = m.div_yield_now
    if "dps_fy" not in m:
        m["dps_fy"] = np.nan
    eps = m.eps_fy.fillna(m.eps_ttm) if "eps_fy" in m else m.eps_ttm
    m["payout"] = m.dps_fy.fillna(m.div_ttm) / eps.where(eps > 0)
    return m


def fill_fcf(m: pd.DataFrame, alt: pd.Series) -> pd.DataFrame:
    """SEC 로 못 구한 FCF 만 야후 값으로 채운다 (체크리스트에 '출처: 야후')."""
    m = m.copy()
    alt = alt.reindex(m.index)
    use = m.fcf.isna() & alt.notna()
    m.loc[use, "fcf"] = alt[use]
    m.loc[use, "fcf_src"] = "yahoo"
    m["fcf_yield"] = m.fcf / m.mcap.where(m.mcap > 0)
    return add_cross_sectional(_add_derived(m, METRIC_CFG)) if use.any() else m   # FCF 비율 지표도 다시


def _derive_leverage(debt, cash, st_inv, ebitda) -> float:
    """순부채/EBITDA. 순현금이면 0, 순부채인데 EBITDA ≤ 0 이면 결측 (레버리지 필터 탈락)."""
    if pd.isna(debt) or pd.isna(cash):
        return np.nan
    nd = debt - cash - (0.0 if pd.isna(st_inv) else st_inv)
    if nd <= 0:
        return 0.0
    return nd / ebitda if pd.notna(ebitda) and ebitda > 0 else np.nan


def _runway_ok(cash, fcf_q):
    """현금이 6분기 이상 버티는지. 최근 분기 FCF ≥ 0 이면 True (inf 를 만들지 않는다)."""
    if pd.isna(fcf_q):
        return np.nan
    if fcf_q >= 0:
        return True
    return bool(cash / -fcf_q >= 6) if pd.notna(cash) else np.nan


def _pct(x: pd.Series, pop: pd.Series) -> pd.Series:
    """pop(불리언) 안 비결측 값 분포에서 x 의 평균 순위 백분위(0~100]. 모집단 밖 종목도 그 분포에 끼워 넣는다 (scoring 도 이 함수)."""
    ref = np.sort(x[pop].dropna().values)
    if not len(ref):
        return pd.Series(np.nan, index=x.index)
    lo, hi = np.searchsorted(ref, x.values, "left"), np.searchsorted(ref, x.values, "right")
    p = ((lo + hi) / 2 + 0.5) / len(ref) * 100   # 동률은 평균 순위 (rank(pct=True) 와 같은 값)
    return pd.Series(np.where(x.notna(), np.minimum(p, 100), np.nan), index=x.index)


def add_cross_sectional(m: pd.DataFrame, min_peers: int = 5) -> pd.DataFrame:
    """유니버스를 모집단으로 하는 동종(SIC 2자리)·전체 비교 지표."""
    m = m.copy()
    pop = m.universe.fillna(False).astype(bool)
    m["sic2"] = (m.sic.astype("Float64") // 100).astype("Float64")
    if "op_margin" not in m:
        m["op_margin"] = m.ebit / m.rev_ttm.where(m.rev_ttm > 0)
    u = m[pop]
    m["peer_n"] = m.sic2.map(u.groupby("sic2").size()).fillna(0)
    ok = m.peer_n >= min_peers

    def med(col):
        return m.sic2.map(u.groupby("sic2")[col].median()).where(ok)

    m["opm_gap"] = med("op_margin") - m.op_margin
    m["ev_ebitda_rel"] = m.ev_ebitda / med("ev_ebitda").where(lambda v: v > 0)
    m["ev_s_rel"] = m.ev_s / med("ev_s").where(lambda v: v > 0)
    m["ret3y_rel"] = m.ret_3y - med("ret_3y")
    gp = pd.Series(np.nan, index=m.index)
    for k, idx in m[ok].groupby("sic2").groups.items():
        gp[idx] = _pct(m.gross_margin[idx], pop[idx])
    m["gm_peer_pct"] = gp
    q = pd.concat([_pct(m.roe, pop), _pct(m.gp_assets, pop), _pct(-m.debt_ratio, pop)], axis=1)
    m["quality_z"] = q.mean(axis=1).where(q.notna().sum(axis=1) >= 2)
    m["rs"] = _pct(m.rs_raw, pop)
    y = u.div_yield_now[u.div_yield_now > 0]
    m["div_yield_med"] = y.median() if len(y) else np.nan
    m["div_yield_x"] = m.div_yield_now / m.div_yield_med
    m["ret12_pct"] = _pct(m.ret_12m, pop)
    m["payout_pct"] = _pct(m.payout.where(m.payout > 0), pop)   # 모집단 = 배당하는 유니버스 종목
    a = u.accruals.dropna()
    m["accrual_flag"] = (m.accruals > a.quantile(0.95)).where(m.accruals.notna()) if len(a) else np.nan
    return m


PX_NEW = ["ret_3m", "ret_9m", "ret_12m", "ret_6_1", "vol_1y", "updown_vol_50", "ret_3y"]
DIV_NEW = ["div_years", "raises12", "no_cut5", "dps_ols5", "yield_min10", "yield_max10", "yield_avg10", "dps_cagr5"]   # prices.fy_dividends
SIC_SETS = {   # 스펙 §6.5 [설계값]
    "is_innov": [(3570, 3579), (3600, 3699), (7370, 7379), (2834, 2836), (3841, 3845), (8731, 8731), (3711, 3711),
                 (3714, 3714), (3721, 3728)],
    "is_tmt": [(3570, 3579), (3600, 3699), (7370, 7379), (3661, 3679), (4800, 4899), (7810, 7829), (2710, 2799),
               (3559, 3559), (3823, 3829)],   # 반도체 장비·계측·광학 (13F 대조: 세서도트 보유 MKSI·COHR)
    "is_commodity": [(1000, 1499), (2900, 2999), (3310, 3399)],
}


def _or_flags(m: pd.DataFrame) -> pd.DataFrame:
    """'또는' 조건 (Cond 는 AND 만) — 오닐 매출, 우드 혁신, 세서도트 수익성."""
    acc = (m.rev_yoy_q > 0) & (m.rev_accel > 0)
    m["rev_ok_oneil"] = ((m.rev_yoy_q >= 0.20) | acc).fillna(False).astype(bool)
    m["innov_ok"] = (m.is_innov.fillna(False).astype(bool) | (m.rnd_ratio >= 0.05).fillna(False)).astype(bool)
    m["sac_profit_ok"] = ((m.op_margin > 0).fillna(False) | ((m.rev_growth >= 0.25) & (m.opm_trend > 0)).fillna(False)).astype(bool)
    return m


FF12 = [  # Fama-French 12 산업 (Ken French 데이터 라이브러리 SIC 정의) — 업종 쏠림 상한용
    ("NoDur", [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)]),
    ("Durbl", [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716), (3750, 3751),
               (3792, 3792), (3900, 3939), (3990, 3999)]),
    ("Manuf", [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629), (3700, 3709),
               (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799), (3830, 3839), (3860, 3899)]),
    ("Enrgy", [(1200, 1399), (2900, 2999)]),
    ("Chems", [(2800, 2829), (2840, 2899)]),
    ("BusEq", [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)]),
    ("Telcm", [(4800, 4899)]),
    ("Utils", [(4900, 4949)]),
    ("Shops", [(5000, 5999), (7200, 7299), (7600, 7699)]),
    ("Hlth", [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)]),
    ("Money", [(6000, 6999)]),
]


def ff12(sic) -> str | None:
    """SIC → Fama-French 12 산업. 범위 밖은 Other, 결측은 None."""
    if sic is None or pd.isna(sic):
        return None
    s = int(sic)
    return next((name for name, rs in FF12 if any(lo <= s <= hi for lo, hi in rs)), "Other")


def _add_derived(m: pd.DataFrame, cfg) -> pd.DataFrame:
    """점수 전략용 현재 시점 파생 지표 (스펙 §6.3, 계획 Task 3 표)."""
    for c in PX_NEW + DIV_NEW + ["dps_fy"]:
        if c not in m:
            m[c] = np.nan
    pos = lambda s: s.where(s > 0)
    st = m.st_inv.fillna(0) if "st_inv" in m else 0.0
    m["net_debt"] = m.debt - m.cash - st
    m["nd_ebitda"] = [_derive_leverage(d, c, si, e) for d, c, si, e in
                      zip(m.debt, m.cash, m.st_inv if "st_inv" in m else [np.nan] * len(m), m.ebitda)]
    m["net_cash_mcap"] = -m.net_debt / pos(m.mcap)
    m["fcf_ev"], m["fcf_ev3"] = m.fcf / pos(m.ev), m.fcf_avg3 / pos(m.ev)
    ab = m.annual_basis.fillna(False).astype(bool) if "annual_basis" in m else pd.Series(False, index=m.index)
    # 외국 기업(ADR)은 본국 주당 EPS 를 ADR 가격으로 나누면 안 된다 → 3년 평균 순이익 / 시가총액
    m["ep3"] = (m.eps_avg3 / pos(m.close)).where(~ab, m.ni_avg3 / pos(m.mcap))
    m["debt_equity"] = m.debt / pos(m.equity)
    m["gm_chg"] = m.gross_margin - m.gm_prev
    # 배당 수익률 위치는 현재 수익률 기준 (10개 회계연도 수익률 범위 안 위치, 0~1)
    rng = (m.yield_max10 - m.yield_min10).where(lambda r: r > 0)
    m["yield_pos10"] = ((m.div_yield_now - m.yield_min10) / rng).clip(0, 1)
    m["yield_rel10"] = m.div_yield_now / pos(m.yield_avg10)
    m["fcf_margin"] = m.fcf / pos(m.rev_ttm)
    m["op_margin"] = m.ebit / pos(m.rev_ttm)
    m["int_cover"] = (m.ebit / pos(m.int_exp_fy.abs())).clip(upper=100)
    no_int = (m.int_exp_fy.isna() | (m.int_exp_fy == 0)) & (m.ebit > 0)
    m.loc[no_int, "int_cover"] = 100.0   # 이자비용 없음 + 흑자 = 상한 (결측으로 두면 무차입 우량주가 부분 데이터가 된다)
    m["accruals"] = (m.ni_ttm - m.ocf_ttm) / pos(m.assets)
    g5 = m.eps_cagr5 + m.div_yield_now.fillna(0)
    m["pegy"] = pos(m.per_now) / pos(g5 * 100)
    lo, hi = 0.10, 0.25
    dist = np.maximum(lo - m.eps_cagr5, 0) + np.maximum(m.eps_cagr5 - hi, 0)
    m["growth_band"] = (1 - 4 * dist).clip(lower=0).where(m.eps_cagr5.notna())
    m["ltd_ni"] = m.lt_debt.fillna(0) / pos(m.ni_ttm)   # 장기부채 태그 없음 = 무차입
    nca = m.net_current_assets
    m["nca_ltd"] = np.where(m.lt_debt > 0, np.minimum(nca / m.lt_debt.where(m.lt_debt > 0), 10.0),
                            np.where(nca > 0, 10.0, np.nan))
    m["nca_ltd"] = m.nca_ltd.where(nca.notna())
    g = np.minimum(np.minimum(m.rev_cagr5_fy, m.fcf_ps_cagr5), 0.06).clip(lower=0)
    m["er"] = m.fcf_sbc_avg3 / pos(m.mcap + m.net_debt.fillna(0)) + g
    sbc = m.sbc_ttm.fillna(m.sbc_fy).fillna(0)
    m["rule40"] = m.rev_growth + (m.fcf - sbc) / pos(m.rev_ttm)
    m["ev_s"] = m.ev / pos(m.rev_ttm)
    m["ev_s_g"] = m.ev_s / pos(m.rev_growth * 100)
    m["runway_ok"] = [_runway_ok(c, f) for c, f in zip(m.cash, m.fcf_q)]
    m["shareholder_yield"] = m.div_yield_now.fillna(0) - m.shares_chg1
    m["fcf_payout"] = (m.dps_fy * m.mcap / pos(m.close)) / pos(m.fcf) if "dps_fy" in m else np.nan
    m["fcf_debt"] = m.fcf / pos(m.liab)
    m["mom_12_1v"], m["mom_6_1v"] = m.ret_12_1 / pos(m.vol_1y), m.ret_6_1 / pos(m.vol_1y)
    m["rs_raw"] = 0.4 * m.ret_3m + 0.2 * m.ret_6m + 0.2 * m.ret_9m + 0.2 * m.ret_12m
    m["inc_roic_x_reinv"] = m.inc_roic5 * m.reinv5
    util = m.sic.astype("Float64").between(4900, 4999).fillna(False).astype(bool)
    m["payout_ok"] = (m.payout <= np.where(util, 0.85, 0.75)).where(m.payout.notna())
    sic = m.sic.astype("Float64")
    known = sic.notna()
    for k, ranges in SIC_SETS.items():
        m[k] = pd.concat([sic.between(a, b) for a, b in ranges], axis=1).any(axis=1).fillna(False).astype("boolean").where(known)
    m["is_clinical_bio"] = (sic.isin([2834, 2836]) & (m.rev_ttm.fillna(0) < 1e8)).fillna(False).astype("boolean").where(known)
    name = m.name.fillna("").astype(str)
    m = _or_flags(m)
    m["ind"] = [ff12(s) for s in m.sic]
    m["is_mlp_bdc"] = (name.str.contains(r" L\.?P\.?$| LP\b", regex=True) | (sic == 6726).fillna(False)).astype(bool)
    return m


def build(q, bal, ann, px, divs, comp, shares, today, cfg=METRIC_CFG, mcap_alt=None, close_m=None) -> pd.DataFrame:
    """ann: fundamentals.attach_balance 를 거친 연간 표 (재무상태표 열이 없으면 이력 지표 일부가 결측). close_m: 월봉 종가 (PER 5년 평균용)."""
    bal_by, ann_by = dict(tuple(bal.groupby("cik"))), dict(tuple(ann.groupby("cik")))
    rows = []
    for cik, g in q.groupby("cik"):
        rows.append({"cik": cik, **_company(g, bal_by.get(cik), cfg, ann_by.get(cik), today), **_annual(ann_by.get(cik)),
                     **_history(ann_by.get(cik), cfg["tax"])})
    m = pd.DataFrame(rows).merge(comp[["cik", "ticker", "name", "sic", "sic_desc"]], on="cik", how="inner")
    m = m.set_index("ticker").join(px).join(divs)
    m["pe_avg5"] = [pe_avg5(close_m[t] if close_m is not None and t in close_m else None, ann_by.get(c))
                    for t, c in zip(m.index, m.cik)]
    # 연간 보고 외국 기업은 회계연도 말 + 20-F 제출 기한(4개월)까지 기다려야 하므로 16개월까지 최신으로 본다
    m["stale"] = (today - m.last_end).dt.days > np.where(m.annual_basis, cfg["stale_days_annual"], cfg["stale_days"])
    m["mcap"] = m.cik.map(shares) * m.close
    if mcap_alt is not None:   # 외국 기업(ADR)은 야후 시가총액 — SEC 주식 수는 본국 보통주 기준
        alt = mcap_alt.reindex(m.index)
        m["mcap"] = alt.where(alt.notna() & m.annual_basis, m.mcap)
    pos = lambda s: s.where(s > 0)
    nz = lambda s: s.where(s != 0)
    # 현재가 기준 밸류에이션
    m["per"] = (m.close / pos(m.eps_ttm)).where(~m.annual_basis, m.mcap / pos(m.ni_ttm))   # 주가 ÷ EPS (ADR 은 시총 ÷ 순이익)
    m["pbr"] = m.mcap / nz(m.equity)                      # 자본잠식이면 음수 그대로
    m["psr"] = m.mcap / pos(m.rev_ttm)
    m["fcf_yield"] = m.fcf / pos(m.mcap)
    m["fcf_src"] = np.where(m.fcf.notna(), "sec", None)
    rest = m.debt + m.preferred.fillna(0) + m.nci.fillna(0) - m.cash - m.st_inv.fillna(0)
    m["ev_ebitda"] = pos(m.mcap + rest) / pos(m.ebitda)
    # 한국판 기준 (KRX 처럼 순이익 기준 PER, 자본잠식이면 PBR 결측)
    m["per_now"] = m.mcap / pos(m.ni_ttm)
    m["per_rel5"] = (m.per_now / m.pe_avg5).where(~m.annual_basis.fillna(False).astype(bool))
    m["pbr_now"] = m.mcap / pos(m.equity)
    m["psr_now"] = m.mcap / pos(m.rev_ttm)
    m["pcr"] = m.mcap / pos(m.ocf_ttm)                    # 멀티팩터 PCR, 세서도트 P/CF
    ev = m.mcap + rest
    m["ev"] = ev
    # 감가상각 TTM 을 못 만들면(현금흐름표 누적값만 보고 → 분기 하나 빔) 최근 회계연도 감가상각으로 (EBIT 있는데 EBITDA 없는 453곳, OTEX)
    m["ebitda"] = m.ebitda.fillna(m.ebit + m.da_fy)
    m["ev_ebitda"] = m.ev_ebitda.fillna(pos(m.mcap + rest) / pos(m.ebitda))
    sic = m.sic.astype("Float64")
    known = sic.notna()   # 업종 코드가 없으면 업종 플래그도 결측 → "기술 기업 제외"·"금융 제외" 같은 조건에서 탈락
    flag = lambda s: s.fillna(False).astype("boolean").where(known)
    m["is_tech"] = flag(pd.concat([sic.between(lo, hi) for lo, hi in cfg["tech_sic"]], axis=1).any(axis=1))
    fin = sic.between(*FIN_SIC).fillna(False).astype(bool)
    m["is_fin"] = flag(sic.between(6000, 6799))      # 마법공식·멀티팩터 제외용 (금융·부동산 투자)
    m["is_util"] = flag(sic.between(4900, 4999))
    m["is_reit"] = flag(sic == 6798)                 # 멀티팩터(한국판) 리츠 제외
    m["gross_margin"] = m.gross_margin_raw.where(~fin)
    # 은행·저축기관은 재무제표 양식에 재고가 없다
    m.loc[sic.isin([6021, 6022, 6029, 6035, 6036]).fillna(False).astype(bool), "inv_sales"] = np.nan
    m["peg"] = m.per / (pos(m.eps_growth) * 100)          # PER ÷ EPS 성장률 (TTM 전년 대비)
    m["ep"], m["bp"], m["sp"], m["cfp"] = (m.ni_ttm / pos(m.mcap), m.equity / pos(m.mcap),
                                           m.rev_ttm / pos(m.mcap), m.ocf_ttm / pos(m.mcap))
    m["ey_ev"] = m.ebit / pos(ev)
    m["per_pbr"] = m.per * m.pbr                        # 그레이엄 PBR×PER (PER 은 흑자일 때만, PBR 은 자본잠식이면 음수)
    m = add_dividend_metrics(m)
    m = _add_derived(m, cfg)
    base = ~m.stale & m.close.notna() & (sic != cfg["spac_sic"]).fillna(True)
    m["universe"] = (base & (m.mcap >= cfg["univ_mcap_min"]) & (m.dollar_volume_20d >= cfg["univ_dv_min"])).astype(bool)
    return add_cross_sectional(m)


# 사이트 '지표 정의' 패널
DEFINITIONS = [
    ("공통", "손익·현금흐름은 최근 4분기 합(TTM), 재무상태표는 최신 분기말, 주가는 현재가. 10년 지표는 SEC 연간(10-K·20-F) 값"),
    ("점수", "점수 지표마다 공통 유니버스 안 백분위(0~100, 높을수록 좋게 방향 맞춤)를 매겨 가중 평균. 가중치의 70% 이상 데이터가 있어야 점수를 낸다"),
    ("업종 중립", "이익률·GP/A·레버리지·P/B·P/S 는 SIC 앞 2자리 업종 안 백분위 (업종 종목 5개 미만이면 유니버스 기준)"),
    ("상위 30", "점수 순. 한 산업(Fama-French 12 분류: 에너지·금융·헬스·사업장비 등)은 최대 9개. 테마 집중이 목적인 우드·세서도트는 예외"),
    ("가중치·임계값", "모두 대가 원칙을 옮긴 설계값 [설계값 · 백테스트 미검증]"),
    ("PER", "시가총액 / 순이익 TTM. 적자면 값 없음"),
    ("PBR", "시가총액 / 자본(지배). 자본잠식이면 값 없음"),
    ("EV", "시가총액 + 이자부채 + 우선주 + 비지배지분 − 현금 − 단기투자"),
    ("EV/EBITDA", "EV / EBITDA TTM. 못 구하면 값 없음"),
    ("FCF", "영업현금흐름 − 설비투자 (TTM). SEC 로 못 구하면 야후 재무제표 최근 4분기 합"),
    ("ROE", "순이익 TTM / 평균 자본(최신·1년 전)"),
    ("ROIC", "EBIT × (1 − 21%) / (자본 + 이자부채 − 현금). 분모가 0 이하이면 값 없음"),
    ("ROIC 10년 중앙값·σ", "최근 10개 회계연도 ROIC 의 중앙값·표준편차 (8년 이상 있을 때)"),
    ("연도 수 조건", "손실 연수·ROIC 10% 미만 연수·흑자 연수 등은 해당 기간 이력이 모두 있어야 계산 (이력이 짧아 유리해지지 않게)"),
    ("로그 기울기·R²", "log(매출 또는 EPS)를 연도에 회귀한 기울기와 설명력. 기간 중 한 해라도 0 이하이면 값 없음"),
    ("EVAR", "연간 EPS 변화의 표준편차 / 평균 |EPS| — 이익 변동성"),
    ("순부채/EBITDA", "(이자부채 − 현금 − 단기투자) / EBITDA. 순현금이면 0, EBITDA 가 0 이하이면 값 없음"),
    ("PEGY", "PER / ((EPS 5년 CAGR + 배당수익률) × 100) — 린치"),
    ("ER (그린버그)", "현금 제외 FCF 수익률(3년 평균 FCF − SBC) / (시총 + 순부채) + min(매출 CAGR, 주당 FCF CAGR, 6%)"),
    ("Rule of 40", "매출 성장률 + (FCF − SBC) / 매출"),
    ("RS (오닐)", "0.4×3개월 + 0.2×6·9·12개월 수익률의 유니버스 백분위 — IBD 공식은 비공개라 근사"),
    ("발생액 주의", "(순이익 − 영업현금흐름) / 총자산 이 유니버스 상위 5% — 배지만, 탈락시키지 않음"),
    ("영업이익률 갭 (웰링)", "동종(SIC 2자리, 5개 이상) 영업이익률 중앙값 − 자기 영업이익률"),
    ("배당 이력", "야후 월별 배당 15년. 연속 지급 연수, 12년 중 인상 횟수, 수익률 위치 = 10년 최저~최고 사이 현재 수익률 위치"),
    ("품질 Z", "ROE·GP/A·(−부채비율) 유니버스 백분위 평균"),
    ("피오트로스키 F", "최근·전년 회계연도 9개 항목(수익성·레버리지·효율) 통과 수"),
    ("외국 기업(20-F·40-F)", "IFRS·현지 통화 재무를 최근 환율로 달러 환산. 연간만 보고하면 분기 지표는 값 없음, 시가총액은 야후(ADR 비율 반영)"),
    ("TTM 대체", "분기 4개로 최근 12개월을 만들 수 없으면(12·16주 분기, 분기 공백) 회계연도 말이 15개월 이내인 최근 회계연도 값. 기간을 섞지 않도록 손익·현금흐름을 함께 바꾼다"),
    ("공통 유니버스", "최근 공시, 주가 있음, 스팩 제외, 시가총액 ≥ $300M, 20일 평균 거래대금 ≥ $1M"),
]
