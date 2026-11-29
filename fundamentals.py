"""facts(long) → 분기 테이블 → 회사별 스냅샷 지표
실행: python fundamentals.py NTRA   (data/quarterly.parquet 에서 최근 8분기 출력 — 10-Q 원문 대조용)"""
import sys

import numpy as np
import pandas as pd

from collect import INSTANT_TAGS, PER_SHARE_TAGS, SHARE_DURATION_TAGS, USD_TAGS

KINDS = (("Q", 80, 100), ("6M", 170, 190), ("9M", 260, 280), ("FY", 350, 380))
PREV = {"6M": "Q", "9M": "6M", "FY": "9M"}   # 같은 start 안에서 바로 앞 누적 구간
# 10년 넘는 흑전 외삽은 날짜 표시 안 함 (overflow 방지)
BREAKEVEN_AT_MAX_Q = 40
IMPAIRMENTS = ["imp_gw", "imp_asset", "imp_ll", "imp_sale", "imp_oil", "imp_intang"]
ONE_OFF = (*IMPAIRMENTS, "restr", "acq", "acq_cash")   # 생긴 분기부터만 태깅되는 항목 (quarterize zero_missing)
ZERO_MISSING = (*ONE_OFF, "disc_ops")                    # 중단영업손익도 생긴 분기부터만 (음수 가능이라 NON_NEGATIVE 에는 없음)
# 재작성 FY − 원본 YTD 차분이 음수가 되는 경우 → 결측
NON_NEGATIVE = ("revenue", "da", "sbc", *ONE_OFF)
SBC_SPIKE = 3   # 가정: 분기 SBC 가 주변 9분기 중앙값의 3배를 넘으면 중앙값 초과분을 일회성(상장 시 일괄 인식)으로 본다


def classify(days):
    for k, lo, hi in KINDS:
        if lo <= days <= hi:
            return k
    return None


def dedupe(df):
    return df.sort_values("filed", kind="stable").drop_duplicates(["cik", "tag", "start", "end"], keep="last")


def quarterize(g: pd.DataFrame, zero_missing=False) -> pd.Series:
    """한 회사·한 지표의 기간 값 → 분기값(index=end). 직접 3M > YTD 차분 > FY−(Q1+Q2+Q3). 못 구하면 없음.
    zero_missing: 앞 누적 구간이 없으면 0 으로 본다 — 일회성 비용은 생긴 분기부터만 태깅되기 때문 (9M 만 있으면 3분기 값)."""
    g = g.assign(kind=[classify((e - s).days) for s, e in zip(g.start, g.end)]).dropna(subset=["kind"])
    fyv = g[g.kind == "FY"].set_index("end").val
    fyv = fyv[~fyv.index.duplicated()]
    direct = g[g.kind == "Q"]
    # 일부 10-K 는 연간 값을 3M Q4 로 태깅 → 10-K 계열 3M 이 FY 와 같은 end·같은 값(0.5% 이내)이면 버리고 차분으로 채운다.
    # 10-Q 등 다른 출처의 3M 은 유지 (S-4 등이 분기값을 364일 FY 로 잘못 태깅한 경우 진짜 분기를 지키기 위해)
    fv = direct.end.map(fyv)
    direct = direct[~(direct.form.astype(str).str.startswith("10-K") & ((direct.val - fv).abs() <= 0.005 * fv.abs()))]
    q = dict(zip(direct.end, direct.val))
    for _, fy in g.groupby("start"):
        cum = {k: (e, v) for k, e, v in zip(fy.kind, fy.end, fy.val)}
        for k, prev in PREV.items():
            if k in cum and (prev in cum or zero_missing) and cum[k][0] not in q:
                q[cum[k][0]] = cum[k][1] - (cum[prev][1] if prev in cum else 0)
    for s, e, v in g.loc[g.kind == "FY", ["start", "end", "val"]].itertuples(index=False):
        if e not in q:
            inside = [x for d, x in q.items() if s < d < e]
            if len(inside) == 3:
                q[e] = v - sum(inside)
    return pd.Series(q, dtype=float).sort_index()


DURATION_TAGS = {**USD_TAGS, **PER_SHARE_TAGS, **SHARE_DURATION_TAGS}


def avg_shares(g: pd.DataFrame) -> pd.Series:
    """가중평균 주식수는 더하는 값이 아니다 → YTD 차분 없이 3개월 값만, 없으면 그 분기말에 끝나는 연간 값(4분기 근사)."""
    g = g.assign(kind=[classify((e - s).days) for s, e in zip(g.start, g.end)])
    qv = g[g.kind == "Q"].drop_duplicates("end").set_index("end").val
    fy = g[g.kind == "FY"].drop_duplicates("end").set_index("end").val
    return pd.concat([qv, fy[~fy.index.isin(qv.index)]]).sort_index().astype(float)


def _pick(facts: pd.DataFrame, tag_map: dict, instant=False) -> pd.DataFrame:
    """지표마다 태그를 최근 4년 값 개수(많은 순, 동률은 후보 순)로 줄 세워 기간별 최상위 값 하나만 남긴다.
    instant=True 면 재무상태표 시점 값(start 없음)."""
    metric = {t: m for m, ts in tag_map.items() for t in ts}
    rank = {t: i for ts in tag_map.values() for i, t in enumerate(ts)}
    # 주총 서류(DEF 14A 등)의 보수-성과 표는 연간 순이익을 천·백만 단위로 다시 보고한다 → 나중 접수라 원본을 덮어쓰므로 제외
    facts = facts[~facts.form.astype(str).str.contains("14[AC]")]
    f = dedupe(facts[facts.start.isna() if instant else facts.start.notna()]).assign(tag=lambda d: d.tag.astype(str))
    f = f[f.tag.isin(metric)].assign(metric=lambda d: d.tag.map(metric), rank=lambda d: d.tag.map(rank))
    recent = f.end >= f.groupby("cik").end.transform("max") - pd.DateOffset(years=4)
    f["cov"] = recent.groupby([f.cik, f.tag]).transform("sum")
    f = f.sort_values(["cov", "rank"], ascending=[False, True], kind="stable")
    return f.drop_duplicates(["cik", "metric", "end"] if instant else ["cik", "metric", "start", "end"])


def balance(facts: pd.DataFrame) -> pd.DataFrame:
    """회사·분기말별 재무상태표 값 (지표마다 커버리지 순 태그, 같은 시점은 최신 접수값)."""
    f = _pick(facts, INSTANT_TAGS, instant=True)
    b = f.pivot_table(index=["cik", "end"], columns="metric", values="val", aggfunc="first").reset_index()
    for m in INSTANT_TAGS:
        if m not in b:
            b[m] = np.nan
    return b[["cik", "end", *INSTANT_TAGS]].sort_values(["cik", "end"]).reset_index(drop=True)


ANNUAL = {m: DURATION_TAGS[m] for m in ("revenue", "op_income", "net_income", "eps_dil", "wsh_dil", "pretax", "nii",
                                        "da", "dep", "amort", "ocf", "capex", "sbc", "gross_profit", "cost_rev", "rnd",
                                        "int_exp", "disc_ops")}
ANNUAL_COLS = ["cik", "fy_end", "revenue", "op_income", "net_income", "eps_dil", "da", "ocf", "capex", "sbc", "gross_profit",
               "rnd", "int_exp", "pretax", "wsh_dil"]
BAL_COLS = ["assets", "equity", "debt", "cash", "assets_cur", "liab_cur", "inventory", "lt_debt", "liab"]


def annual(facts: pd.DataFrame) -> pd.DataFrame:
    """회계연도(350~380일) 값만 — 10년·5년 성장률, 연속 흑자 판정용."""
    f = _pick(facts[facts.form.astype(str).str.startswith(("10-K", "20-F", "40-F"))], ANNUAL)   # 10-Q 의 최근 12개월 값 제외 (AMZN)
    f = f[[classify((e - s).days) == "FY" for s, e in zip(f.start, f.end)]].drop_duplicates(["cik", "metric", "end"])
    a = f.pivot_table(index=["cik", "end"], columns="metric", values="val", aggfunc="first").reset_index()
    for m in ANNUAL:
        if m not in a:
            a[m] = np.nan
    a["eps_dil"] = a.eps_dil.fillna(a.net_income / a.wsh_dil.where(a.wsh_dil > 0))   # EPS 태그 없는 회사
    a["da"] = a.da.fillna(a.dep + a.amort.fillna(0))
    a["op_income"] = a.op_income.fillna(a.pretax).fillna(a.nii)   # 은행 → 세전이익, BDC → 순투자이익
    a["gross_profit"] = a.gross_profit.fillna(a.revenue - a.cost_rev)
    a["net_income"] = a.net_income - a.disc_ops.fillna(0)   # 분기와 같은 계속영업 기준
    a = a.rename(columns={"end": "fy_end"})[ANNUAL_COLS]
    return a.sort_values(["cik", "fy_end"]).reset_index(drop=True)


def split_adjust_facts(facts: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """분할 날짜 전에 끝나고 전에 공시된 주당 값은 ÷ 비율, 주식 수는 × 비율 (분할 후 공시는 SEC 규정상 이미 소급 수정).
    events: (cik, date, ratio). 날짜는 야후 월봉 기준(그 달 1일) — 분할 달 초에 낸 공시는 수정된 것으로 본다."""
    if events is None or events.empty:
        return facts
    from collect import ALL_PER_SHARE, ALL_SHARE_DURATION
    per_share = set(ALL_PER_SHARE)
    shares = set(ALL_SHARE_DURATION) | {"shares_dei", "shares_gaap", "shares_wavg"}
    f = facts.copy()
    tag = f.tag.astype(str)
    kind = np.where(tag.isin(per_share), -1, np.where(tag.isin(shares), 1, 0))
    val = f.val.astype(float).values
    for cik, ev in events.groupby("cik"):
        on = (f.cik == cik).values & (kind != 0)
        if not on.any():
            continue
        for d, r in zip(ev.date, ev.ratio):
            hit = on & (f.filed < d).values & (f.end < d).values
            val = np.where(hit, val * np.power(r, kind.astype(float)), val)
    f["val"] = val
    return f


def attach_balance(ann: pd.DataFrame, bal: pd.DataFrame, tol_days: int = 45) -> pd.DataFrame:
    """회계연도 말(±tol_days 가장 가까운) 재무상태표 값을 연간 표에 붙인다 — 10년 ROIC·자본 이력용."""
    b = bal.copy()
    for c in ("assets", "equity", "equity_total", "nci", "lt_debt", "st_debt", "debt_alt", "cash", "st_inv", "assets_cur",
              "liab_cur", "inventory", "liab"):
        if c not in b:
            b[c] = np.nan
    b["equity"] = b.equity.fillna(b.equity_total - b.nci.fillna(0))   # 지배 자본 태그 없이 비지배 포함 자본만 (AVGO·AT&T)
    both_missing = b.lt_debt.isna() & b.st_debt.isna()
    b["debt"] = (b.lt_debt.fillna(0) + b.st_debt.fillna(0)).where(~both_missing, b.debt_alt)
    b["cash"] = b.cash + b.st_inv.fillna(0)
    b = b[["cik", "end", *BAL_COLS]].dropna(subset=["end"]).sort_values("end")
    left = ann.drop(columns=[c for c in BAL_COLS if c in ann]).sort_values("fy_end")
    out = pd.merge_asof(left, b, left_on="fy_end", right_on="end", by="cik", direction="nearest",
                        tolerance=pd.Timedelta(days=tol_days)).drop(columns="end")
    return out.sort_values(["cik", "fy_end"]).reset_index(drop=True)


def _ttm_ready(d: pd.DataFrame) -> bool:
    """최근 4개 분기로 순이익 TTM 을 만들 수 있나 (간격 정상)."""
    if len(d) < 4 or "net_income" not in d or d.net_income.iloc[-4:].isna().any():
        return False
    return 250 <= (d.index[-1] - d.index[-4]).days <= 300


def annual_quarters(gc: pd.DataFrame, years: int = 3) -> pd.DataFrame | None:
    """연간만 보고하는 회사(외국 20-F·40-F): 최근 회계연도 값을 네 분기말에 1/4 씩 → TTM = 회계연도 값, 전년 대비 = 회계연도 대비.
    가중평균 주식수는 나누지 않는다. 분기 대비(QoQ)는 의미가 없어 metrics 가 annual_basis 로 결측 처리한다."""
    fy = gc[[classify((e - s).days) == "FY" for s, e in zip(gc.start, gc.end)]]
    if fy.empty:
        return None
    t = fy.pivot_table(index="end", columns="metric", values="val", aggfunc="first").sort_index()
    t = t[t.index >= t.index.max() - pd.DateOffset(years=years - 1, days=20)]
    rows = []
    for e, r in t.iterrows():
        for k in (9, 6, 3, 0):
            v = {m: (x if m in SHARE_DURATION_TAGS else x / 4) for m, x in r.items()}
            rows.append({"end": (e - pd.DateOffset(months=k)).normalize(), **v})
    return pd.DataFrame(rows).set_index("end")


def quarterly(facts: pd.DataFrame) -> pd.DataFrame:
    """지표별로 고른 기간 값을 분기화 (직접 3M > YTD 차분 > FY − 세 분기).
    최근 회계연도 보고서가 20-F·40-F(외국 기업)이고 분기 TTM 을 못 만들면 회계연도 값으로 (annual_basis=True)."""
    f = _pick(facts, DURATION_TAGS)
    out = []
    for cik, gc in f.groupby("cik"):
        cols = {m: avg_shares(g) if m in SHARE_DURATION_TAGS else quarterize(g, m in ZERO_MISSING)
                for m, g in gc.groupby("metric")}
        d = pd.DataFrame(cols)
        basis = False
        fy = gc[[classify((e - s).days) == "FY" for s, e in zip(gc.start, gc.end)]]
        foreign = len(fy) and str(fy.sort_values(["end", "filed"]).form.iloc[-1]).startswith(("20-F", "40-F"))
        if foreign and (d.empty or not _ttm_ready(d.sort_index())):   # 외국 기업 양식(20-F·40-F)인데 분기 TTM 을 못 만들면
            a = annual_quarters(gc)
            if a is not None:
                d, basis = a, True
        if d.empty:
            continue
        d.index.name = "end"
        out.append(d.reset_index().assign(cik=cik, annual_basis=basis))
    q = pd.concat(out, ignore_index=True)
    for m in DURATION_TAGS:
        if m not in q:
            q[m] = np.nan
    q["da"] = q.da.fillna(q.dep + q.amort.fillna(0))
    q["revenue"] = q.revenue.fillna(q.rev_fin)   # 은행·BDC
    q["net_income"] = q.net_income - q.disc_ops.fillna(0)   # 계속영업 기준 (중단영업 매각이익 제외 — ZD·OXY)
    q["eps_dil"] = q.eps_cont.fillna(q.eps_dil)
    # EPS: 희석 → 기본(DMLP·NRT 는 기본만 보고) → 순이익 / 가중평균 주식수(BAM·WLKP)
    q["eps_dil"] = q.eps_dil.fillna(q.eps_basic).fillna(q.net_income / q.wsh_dil.where(q.wsh_dil > 0))
    # 매출총이익: 같은 분기말의 매출 − 매출원가로 채운다. 매출총이익률이 −100%~100% 밖이면 태그 혼선(옛 매출 태그 등) → 결측
    q["gross_profit"] = q.gross_profit.fillna(q.revenue - q.cost_rev)
    q.loc[~(q.gross_profit / q.revenue).between(-1, 1), "gross_profit"] = np.nan
    for m in NON_NEGATIVE:
        q.loc[q[m] < 0, m] = np.nan
    # 비용은 총비용(매출 − 영업이익)을 넘을 수 없다 → 넘으면 원본 단위 오류 (ASBP: 매출 $28K 에 SBC $134억)
    costs = (q.revenue - q.op_income).fillna(np.inf)
    q.loc[q.sbc > costs, "sbc"] = np.nan
    # 일회성 비용 = max(손상차손 중 가장 큰 것, 구조조정) + 인수 비용 + SBC 급증분
    # 손상 태그끼리, 구조조정과 손상끼리 겹쳐 보고하는 회사가 많아 더하지 않는다 (과소 계상 쪽이 가짜 흑전보다 안전)
    med = q.groupby("cik").sbc.transform(lambda s: s.rolling(9, center=True, min_periods=3).median())
    spike = (q.sbc - med).where((q.sbc > SBC_SPIKE * med) & (med > 0), 0).fillna(0)
    one_off = np.maximum(q[IMPAIRMENTS].max(axis=1).fillna(0), q.restr.fillna(0)) + q.acq.fillna(0)
    q["special"] = np.minimum(one_off + spike, costs)
    q["ebitda"] = q.op_income + q.da
    # 영상 기준 조정 EBITDA(+SBC). SBC 미보고 ≈ 0 → 조정 EBITDA ≥ 일반 EBITDA 유지. op_income·da 결측은 결측.
    q["adj_ebitda"] = q.op_income + q.da + q.sbc.fillna(0)
    return q[["cik", "end", *DURATION_TAGS, "special", "ebitda", "adj_ebitda", "annual_basis"]].sort_values(["cik", "end"]).reset_index(drop=True)


def ttm_at(g: pd.DataFrame, col: str, i: int) -> float:
    """i 행까지 최근 4분기 합. 4개 모두 있고 간격이 80~100일일 때만."""
    if i < 3:
        return np.nan
    w = g.iloc[i - 3:i + 1]
    if w[col].isna().any() or not w.end.diff().dt.days.iloc[1:].between(80, 100).all():
        return np.nan
    return float(w[col].sum())


def cagr(now, past, years) -> float:
    if not (np.isfinite(now) and np.isfinite(past)) or past <= 0 or now <= 0:
        return np.nan
    return (now / past) ** (1 / years) - 1


def breakeven_q(now, year_ago):
    """전년 동기 대비 영업적자 축소 속도(분기당)로 직선 외삽 → 0 도달까지 분기 수. 이미 흑자 0.0, 개선 없음/결측 None.
    영상 수치 역산으로 맞춘 식: NTRA −110.4→−75.8 = 8.8분기, SPCX −970→−143 = 26Q3."""
    if not (np.isfinite(now) and np.isfinite(year_ago)):
        return None
    if now >= 0:
        return 0.0
    step = (now - year_ago) / 4
    return round(float(-now / step), 6) if step > 0 else None


def ago(g: pd.DataFrame, col: str, i: int, k: int) -> float:
    """i 행에서 k 분기 전 값. 분기 공백으로 행이 밀렸으면 결측."""
    j = row_ago(g, i, k)
    return np.nan if j is None else float(g[col][j])


def row_ago(g: pd.DataFrame, i: int, k: int):
    """k 분기 전 분기말(±20일)에 해당하는 행 번호. 행 위치가 아니라 날짜로 찾는다 (공백·상장 직후 대응)."""
    d = (g.end - (g.end[i] - pd.DateOffset(months=3 * k))).abs()
    j = int(d.idxmin())
    return j if j < i and d[j].days <= 20 else None


def turn_types(g: pd.DataFrame, col: str, i: int) -> str:
    """흑전 유형 (영상 슬라이드 50): QoQ = 직전 분기 적자, YoY = 전년 동기 적자, TTM = 한 분기 전 TTM 적자 → 최근 TTM 흑자."""
    now = g[col][i]
    out = [name for name, k in (("QoQ", 1), ("YoY", 4)) if now > 0 and ago(g, col, i, k) < 0]
    if ttm_at(g, col, i) > 0 and ttm_at(g, col, i - 1) < 0:
        out.append("TTM")
    return "/".join(out)


def ratio(a, b) -> float:
    return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan


def latest_shares(facts: pd.DataFrame) -> pd.Series:
    """dei 우선, 없으면 us-gaap. 가중평균(전 클래스 합)이 1.15배 넘으면 가중평균 — 백테스트 us_mktcap.combine 축소판."""
    tags = ["shares_dei", "shares_gaap", "shares_wavg"]
    s = facts[facts.tag.astype(str).isin(tags) & (facts.val > 0)].assign(tag=lambda d: d.tag.astype(str))
    last = s.sort_values(["filed", "end"]).groupby(["cik", "tag"]).val.last().unstack().reindex(columns=tags)
    base = last.shares_dei.fillna(last.shares_gaap)
    return base.where(~(last.shares_wavg > 1.15 * base), last.shares_wavg).fillna(last.shares_wavg)


def crypto_gl(facts: pd.DataFrame) -> pd.Series:
    """회사별 가장 최근 기간의 코인 평가·처분손익 크기(분기 환산). 분기 값 우선, 반기·연간 값이면 분기 평균.
    ponytail: 기간 평균 — 분기 영업이익과 맞비교용 근사. 정확히 하려면 다른 지표처럼 분기화."""
    c = facts[facts.tag.astype(str) == "crypto_gl"]
    c = c.assign(days=(c.end - c.start).dt.days, val=c.val.abs().astype(float))
    c = c[c.end == c.groupby("cik").end.transform("max")]
    c = c[c.days == c.groupby("cik").days.transform("min")]
    return (c.val / (c.days / 91).round().clip(lower=1)).groupby(c.cik).max()


def snapshot(q: pd.DataFrame, today, years=3, stale_days=135, cagr_fallback=False) -> pd.DataFrame:
    rows = []
    for cik, g in q.groupby("cik"):
        g = g.reset_index(drop=True)
        i, last = len(g) - 1, g.iloc[-1]
        rev = ttm_at(g, "revenue", i)
        for y in range(years, 0 if cagr_fallback else years - 1, -1):   # 이력 부족이면 y년 → 1년으로 줄여 시도
            target = last.end - pd.DateOffset(years=y)
            j = int((g.end - target).abs().idxmin())
            past = ttm_at(g, "revenue", j) if abs((g.end[j] - target).days) <= 45 else np.nan
            rc = cagr(rev, past, y)
            if not np.isnan(rc):
                break
        else:
            y = np.nan
        sbc = ttm_at(g, "sbc", i)
        sp = g.special.fillna(0) if "special" in g else 0.0
        g = g.assign(adj_op=g.op_income + g.sbc.fillna(0),     # 조정 영업이익 = GAAP 영업이익 + SBC
                     op_ex=g.op_income + sp, ebitda_ex=g.ebitda + sp)   # 일회성 비용을 되돌린 값 — 흑전·흑전 추정의 기준
        rev_y1 = ago(g, "revenue", i, 4)
        y1 = row_ago(g, i, 4)
        opx, opx_y1 = g.op_ex[i], ago(g, "op_ex", i, 4)
        bq = breakeven_q(opx, opx_y1)
        bm = breakeven_q(ratio(opx, last.revenue), ratio(opx_y1, rev_y1))   # 이익률 개선 속도 기준
        pos = (g.op_ex > 0).to_numpy()[::-1]
        run = len(pos) if pos.all() else int(np.argmin(pos))               # 최근부터 연속 흑자 분기 수
        rows.append({
            "cik": cik, "last_end": last.end, "stale": (today - last.end).days > stale_days,
            "revenue_q": last.revenue, "op_income_q": last.op_income, "ebitda_q": last.ebitda,
            "adj_ebitda_q": last.adj_ebitda,
            "rev_ttm": rev, "rev_cagr": rc, "rev_cagr_years": y if rc == rc else np.nan,
            "sbc_ratio": sbc / rev if rev > 0 else np.nan,
            "ocf_ttm": ttm_at(g, "ocf", i),
            "rev_yoy_q": ratio(last.revenue, rev_y1) - 1, "rev_yoy_ttm": ratio(rev, ttm_at(g, "revenue", y1 if y1 is not None else -1)) - 1,
            "turn_op": turn_types(g, "op_ex", i), "turn_ebitda": turn_types(g, "ebitda_ex", i),
            "loss_q_8": int((g.op_ex.iloc[max(0, i - 8):i] < 0).sum()),
            "acq_3y": float(g.get("acq_cash", pd.Series(0.0, index=g.index)).iloc[max(0, i - 11):i + 1].fillna(0).sum()),
            "profit_run": run,
            "op_ttm": ttm_at(g, "op_income", i), "op_ex_q": opx, "op_ex_y1": opx_y1,   # op_ex = 일회성 비용 제외
            "op_margin_q": ratio(opx, last.revenue), "op_margin_y1": ratio(opx_y1, rev_y1),
            "adj_op_margin_q": ratio(g.adj_op[i], last.revenue), "adj_op_margin_y1": ratio(ago(g, "adj_op", i, 4), rev_y1),
            "ni_ttm": ttm_at(g, "net_income", i),
            "ni_2q_pos": bool(last.net_income > 0 and ago(g, "net_income", i, 1) > 0),
            "breakeven_q": np.nan if bq is None else bq,
            "breakeven_margin_q": np.nan if bm is None else bm,
            "breakeven_at": None if bm is None or bm > BREAKEVEN_AT_MAX_Q
            else str((last.end + pd.DateOffset(months=3 * int(np.ceil(bm)))).to_period("Q")),   # Part 2 필터와 같은 이익률 기준
            "op_income_8q": g.op_income.iloc[-8:].tolist(),
            "ends_8q": [d.strftime("%Y-%m-%d") for d in g.end.iloc[-8:]],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from pathlib import Path
    d = Path(__file__).parent / "data"
    comp = pd.read_parquet(d / "companies.parquet")
    cik = comp.loc[comp.ticker == sys.argv[1].upper(), "cik"]
    if cik.empty:
        raise SystemExit(f"{sys.argv[1]} 없음")
    q = pd.read_parquet(d / "quarterly.parquet")
    print(q[q.cik == cik.iloc[0]].tail(8).to_string(index=False))
