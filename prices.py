"""yfinance 일괄 다운로드 (개인용 — 야후 약관상 재배포 금지)
- 일봉 2년: 종가, 20일 평균 거래대금, 전일 대비, 52주(최근 252거래일) 위치, 6개월·12-1 수익률
- 월봉 7년 + 배당: 배당수익률, 5년 평균 배당수익률, 배당 연속 증가 연수"""
import time

import numpy as np
import pandas as pd
import yfinance as yf

COLS = ["close", "dollar_volume_20d", "pos_52w", "ret_6m", "chg_1d", "high52_ratio", "ret_12_1", "k_ratio", "div_ttm",
        "ret_3m", "ret_9m", "ret_12m", "ret_6_1", "vol_1y", "updown_vol_50"]


def k_ratio(c: pd.Series) -> float:
    """한국판 calc_k_ratio: 이력 200일 이상일 때 최근 252거래일 로그 주가 회귀 기울기 / 기울기 표준오차."""
    c = c.dropna()
    if len(c) < 200:
        return np.nan
    y = np.log(c.iloc[-252:].to_numpy(dtype=float))
    x = np.arange(len(y), dtype=float)
    b, a = np.polyfit(x, y, 1)
    se = np.sqrt(((y - a - b * x) ** 2).sum() / (len(y) - 2) / ((x - x.mean()) ** 2).sum())
    return b / se if se > 0 else np.nan


def summarize(close: pd.DataFrame, volume: pd.DataFrame, divs: pd.DataFrame | None = None) -> pd.DataFrame:
    if close.empty:                                     # 청크 전체 실패 → 전부 NaN
        return pd.DataFrame(index=pd.Index(close.columns, name="ticker"), columns=COLS, dtype=float)
    c = close.ffill()
    last, high = c.iloc[-1], c.tail(252).max()         # 52주 = 최근 252거래일 (2년을 받아도 2년 고가가 되지 않게)
    out = pd.DataFrame({"close": last,
                        "dollar_volume_20d": (close * volume).tail(20).mean(),
                        "pos_52w": last / high - 1,
                        "ret_6m": last / c.shift(126).iloc[-1] - 1,           # 126거래일 ≈ 6개월, 이력 부족이면 결측
                        "chg_1d": last / c.iloc[-2] - 1 if len(c) > 1 else np.nan,
                        "high52_ratio": last / high,
                        "ret_12_1": c.shift(21).iloc[-1] / c.shift(252).iloc[-1] - 1,   # 직전 1개월 제외 12개월
                        "k_ratio": close.apply(k_ratio),
                        # 오닐 RS 근사(3·6·9·12개월), 6-1 모멘텀, 1년 변동성, 50일 상승/하락 거래량
                        "ret_3m": last / c.shift(63).iloc[-1] - 1, "ret_9m": last / c.shift(189).iloc[-1] - 1,
                        "ret_12m": last / c.shift(252).iloc[-1] - 1,
                        "ret_6_1": c.shift(21).iloc[-1] / c.shift(126).iloc[-1] - 1,
                        "vol_1y": c.pct_change().tail(252).std() * np.sqrt(252),
                        "updown_vol_50": _updown(c, volume)})
    out["div_ttm"] = np.nan                     # 배당 자료가 없으면 모름(결측) — 무배당 0 과 구분
    if divs is not None and len(divs):   # 일별 배당 기준일로 최근 365일 합 — 월 단위 12칸은 경계의 지급 1회를 놓친다(KO)
        recent = divs[divs.index > close.index[-1] - pd.Timedelta(days=365)]
        out["div_ttm"] = recent.fillna(0).sum().reindex(out.index).fillna(0.0)
    out.index.name = "ticker"
    return out


def _download(tickers, chunk, **kw):
    """청크별 yf.download (청크 사이 1초 쉼)."""
    parts = []
    for i in range(0, len(tickers), chunk):
        parts.append(yf.download(tickers[i:i + chunk], auto_adjust=False, progress=False, threads=True, **kw))
        time.sleep(1)                                   # 야후 레이트리밋 완화
    return parts


def fetch(tickers: list[str], chunk: int = 400, end=None) -> pd.DataFrame:
    """end 를 주면 그날까지의 주가(기준일 재현용). 없으면 최근 2년.
    야후 과거 종가는 이후 액면분할만큼 조정돼 있다 → 오늘까지 받아 end 뒤 분할 배수를 곱해 그날 실제 종가로 되돌린다.
    (거래대금 = 조정 종가 × 조정 거래량 이라 분할과 무관, 수익률·52주 비율도 같은 배수라 무관)"""
    span = {"period": "2y", "actions": True} if end is None else {"start": end - pd.Timedelta(days=740), "actions": True}
    parts = []
    for d in _download(tickers, chunk, **span):
        close, vol = d["Close"], d["Volume"]
        dv = d["Dividends"] if "Dividends" in d else None
        if end is None:
            parts.append(summarize(close, vol, dv))
        else:
            s = summarize(close[close.index <= end], vol[vol.index <= end], None if dv is None else dv[dv.index <= end])
            if "Stock Splits" in d:
                sp = d["Stock Splits"]
                f = sp[sp.index > end].replace(0, 1).prod().reindex(s.index).fillna(1)
                s["close"] *= f
                s["div_ttm"] *= f   # 야후 배당도 이후 분할만큼 조정돼 있다 — 종가와 같은 배수로 되돌린다
            parts.append(s)
    out = pd.concat(parts)
    out = out[~out.index.duplicated()].reindex(tickers)
    print(f"  주가 {out.close.notna().sum()}/{len(tickers)}종목 (실패 {out.close.isna().sum()})")
    return out


def _fcf_ttm(qcf: pd.DataFrame, acf: pd.DataFrame, today: pd.Timestamp) -> float:
    """야후 현금흐름표: 최근 4분기(간격 정상, 최신이 200일 이내) FCF 합, 안 되면 최근 연간(460일 이내)."""
    for df, n, age in ((qcf, 4, 200), (acf, 1, 460)):
        if df is None or df.empty or "Free Cash Flow" not in df.index:
            continue
        s = df.loc["Free Cash Flow"].dropna().sort_index(ascending=False)
        if len(s) < n or (today - s.index[0]).days > age:
            continue
        s = s.iloc[:n]
        if n == 4 and not 250 <= (s.index[0] - s.index[3]).days <= 300:
            continue
        return float(s.sum())
    return np.nan


def yahoo_fcf(tickers: list[str], cache, max_age_days: int = 7) -> pd.Series:
    """SEC 로 FCF 를 못 구한 종목만 야후 재무제표로. 종목마다 요청이라 느려서 7일 캐시."""
    today = pd.Timestamp.today().normalize()
    old = pd.read_parquet(cache) if cache.exists() else pd.DataFrame({"fcf": [], "fetched": pd.to_datetime([])})
    fresh = old[old.fetched >= today - pd.Timedelta(days=max_age_days)]
    got = {}
    for t in [t for t in tickers if t not in fresh.index]:
        try:
            tk = yf.Ticker(t)
            got[t] = _fcf_ttm(tk.quarterly_cashflow, tk.cashflow, today)
        except Exception:   # 종목 하나 실패가 전체를 멈추지 않게 — 결측으로 남긴다
            got[t] = np.nan
        time.sleep(0.2)
    new = pd.DataFrame({"fcf": pd.Series(got, dtype=float), "fetched": today})
    allc = pd.concat([fresh[~fresh.index.isin(new.index)], new])
    allc.index.name = "ticker"
    allc.to_parquet(cache)
    print(f"  야후 FCF 보조 {allc.fcf.reindex(tickers).notna().sum()}/{len(tickers)}종목 (새로 받음 {len(got)})")
    return allc.fcf.reindex(tickers)


def fx_to_usd(facts: pd.DataFrame, cache) -> pd.DataFrame:
    """외국 기업 보고 통화(EUR·JPY·DKK…)를 최근 환율로 달러 환산. 성장률·이익률은 같은 통화끼리라 영향 없고,
    PER·PBR 같은 주가 대비 지표만 달러로 맞춘다. ponytail: 과거 값에도 현재 환율 — 기간별 환율은 필요해지면."""
    curs = sorted(c for c in facts.cur.dropna().unique() if c != "USD")
    rates = pd.Series(dtype=float)
    try:
        d = yf.download([f"{c}USD=X" for c in curs], period="10d", progress=False, auto_adjust=False)["Close"]
        d = d.to_frame() if isinstance(d, pd.Series) else d
        rates = d.ffill().iloc[-1].rename(lambda t: t[:3]).dropna()
        rates.rename("rate").to_frame().to_parquet(cache)
    except Exception as e:   # 오프라인·야후 실패 → 지난 환율
        if cache.exists():
            rates = pd.read_parquet(cache).rate
        print(f"  ⚠️ 환율 다운로드 실패({e}) → {'지난 값' if len(rates) else '외국 통화 제외'}")
    rate = facts.cur.astype(object).map({**rates.to_dict(), "USD": 1.0})
    out = facts.assign(val=facts.val * rate.where(facts.cur.notna(), 1.0))
    print(f"  환율 환산 {len(rates)}/{len(curs)}개 통화, 비달러 행 {int((facts.cur.notna() & (facts.cur != 'USD')).sum()):,}")
    return out[out.val.notna()]


def yahoo_mcap(tickers: list[str], cache, max_age_days: int = 7) -> pd.Series:
    """외국 기업(ADR) 시가총액 — SEC 주식 수는 본국 보통주라 ADR 1주 ≠ 1주(TSM 1:5). 야후 값(달러)으로 대체. 7일 캐시."""
    today = pd.Timestamp.today().normalize()
    old = pd.read_parquet(cache) if cache.exists() else pd.DataFrame({"mcap": [], "fetched": pd.to_datetime([])})
    fresh = old[old.fetched >= today - pd.Timedelta(days=max_age_days)]
    got = {}
    for t in [t for t in tickers if t not in fresh.index]:
        try:
            got[t] = float(yf.Ticker(t).fast_info["market_cap"])
        except Exception:   # 종목 하나 실패가 전체를 멈추지 않게
            got[t] = np.nan
        time.sleep(0.2)
    new = pd.DataFrame({"mcap": pd.Series(got, dtype=float), "fetched": today})
    allc = pd.concat([fresh[~fresh.index.isin(new.index)], new])
    allc.index.name = "ticker"
    allc.to_parquet(cache)
    print(f"  야후 시가총액(외국 기업) {allc.mcap.reindex(tickers).notna().sum()}/{len(tickers)}종목")
    return allc.mcap.reindex(tickers)


def fetch_monthly(tickers: list[str], chunk: int = 400, end=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """월봉 16년 종가·월별 배당(10·12년 배당 조건용)·분할 비율(월별, 없으면 0). 실패 종목은 1회 재시도, 그래도 없으면 NaN 열."""
    end_ = pd.Timestamp.today().normalize() if end is None else end   # 16년 → 완결 회계연도 15개
    span = {"start": end_ - pd.DateOffset(years=16), "end": end_ + pd.Timedelta(days=1)}

    def get(ts):
        cs, ds, ss = [], [], []
        for d in _download(ts, chunk, interval="1mo", actions=True, **span):
            if len(d["Close"]):
                cs.append(d["Close"])
                ds.append(d["Dividends"] if "Dividends" in d and len(d["Dividends"]) else d["Close"] * 0)
                ss.append(d["Stock Splits"] if "Stock Splits" in d and len(d["Stock Splits"]) else d["Close"] * 0)
        if not cs:
            return tuple(pd.DataFrame(columns=ts, dtype=float) for _ in range(3))
        return pd.concat(cs, axis=1), pd.concat(ds, axis=1), pd.concat(ss, axis=1)

    close, div, spl = get(tickers)
    miss = [t for t in tickers if t not in close or close[t].isna().all()]
    if miss and len(miss) < len(tickers):
        c2, d2, s2 = get(miss)
        close = pd.concat([close.drop(columns=miss, errors="ignore"), c2], axis=1)
        div = pd.concat([div.drop(columns=miss, errors="ignore"), d2], axis=1)
        spl = pd.concat([spl.drop(columns=miss, errors="ignore"), s2], axis=1)
    close, div, spl = (x.loc[:, ~x.columns.duplicated()].reindex(columns=tickers) for x in (close, div, spl))
    print(f"  월봉·배당 {close.notna().any().sum()}/{len(tickers)}종목")
    return close, div, spl


def split_events(spl: pd.DataFrame) -> pd.DataFrame:
    """월별 분할 비율 표 → (ticker, date, ratio) 행. ratio = 새 주식 수 / 옛 주식 수 (역분할 < 1)."""
    if spl is None or spl.empty:
        return pd.DataFrame(columns=["ticker", "date", "ratio"])
    s = spl.stack().rename("ratio").reset_index()
    s.columns = ["date", "ticker", "ratio"]
    s = s[(s.ratio > 0) & (s.ratio != 1)]
    return s[["ticker", "date", "ratio"]].reset_index(drop=True)


def _updown(c: pd.DataFrame, volume: pd.DataFrame) -> pd.Series:
    """최근 50거래일 상승일 거래량 합 / 하락일 거래량 합 (하락일이 없으면 결측)."""
    ch, v = c.diff().tail(50), volume.reindex_like(c).tail(50)
    up, dn = v.where(ch > 0).sum(), v.where(ch < 0).sum()
    return up / dn.where(dn > 0)


def _div_history(dps: list, yld: list, years: int) -> dict:
    """최근부터 거꾸로 쌓인 회계연도 주당배당(dps[0] = 최근)·수익률로 장기 배당 지표."""
    d = dps[::-1]   # 오래된 것부터
    out = {"div_years": years, "raises12": np.nan, "no_cut5": np.nan, "dps_ols5": np.nan, "yield_min10": np.nan,
           "yield_max10": np.nan, "yield_avg10": np.nan, "dps_cagr5": np.nan}
    if len(d) >= 13:
        t = d[-13:]
        out["raises12"] = sum(b > a for a, b in zip(t, t[1:]))
    if len(d) >= 6:
        t = d[-6:]
        out["no_cut5"] = bool(all(b >= a for a, b in zip(t, t[1:])))
        if np.mean(t) > 0:
            out["dps_ols5"] = float(np.polyfit(np.arange(6), t, 1)[0] / np.mean(t))
        if t[0] > 0 and t[-1] > 0:
            out["dps_cagr5"] = (t[-1] / t[0]) ** (1 / 5) - 1
    y = [v for v in yld[:10] if pd.notna(v)]
    if len(yld) >= 10 and len(y) == 10:
        out["yield_min10"], out["yield_max10"], out["yield_avg10"] = min(y), max(y), float(np.mean(y))
    return out


def ret_months(close_m: pd.DataFrame, months: int) -> pd.Series:
    """마지막 월 종가 / months 개월 전 월 종가 − 1 (웰링 3년 상대 수익률용)."""
    c = close_m.ffill()
    if len(c) <= months:
        return pd.Series(np.nan, index=close_m.columns, name=f"ret_{months // 12}y")
    return (c.iloc[-1] / c.iloc[-1 - months] - 1).rename(f"ret_{months // 12}y")


def spy_regime(close: pd.Series) -> str:
    """오닐 M: 종가 > 200일 이동평균이면 상승장."""
    c = close.dropna()
    if len(c) < 200:
        return "알 수 없음"
    return "상승장" if c.iloc[-1] > c.tail(200).mean() else "조정장"


def fy_dividends(close_m: pd.DataFrame, div_m: pd.DataFrame, fy_end: pd.Series) -> pd.DataFrame:
    """회계연도 배당.
    주당배당금 = 회계연도 12개월 지급 합, 배당수익률 = 그 / 회계연도말 월 종가, 5년 평균 = 최근 5개 회계연도 수익률 평균."""
    cols = ["dps_fy", "div_yield", "div_yield_5y", "div_growth_years", "div_spike", "div_years", "raises12", "no_cut5",
            "dps_ols5", "yield_min10", "yield_max10", "yield_avg10", "dps_cagr5"]
    out = {}
    for t in div_m.columns:
        e = fy_end.get(t)
        if pd.isna(e) or t not in close_m or close_m[t].isna().all():
            continue
        c, dv = close_m[t], div_m[t].fillna(0)
        first = c.first_valid_index()
        dps, yld = [], []
        for k in range(15):
            hi = e - pd.DateOffset(years=k)
            lo = hi - pd.DateOffset(years=1)
            px = c[c.index <= hi].dropna()
            if px.empty or first > lo + pd.Timedelta(days=31) or (hi - px.index[-1]).days > 40:
                break   # 그해 12개월이 다 없으면 거기서 멈춘다
            dps.append(float(dv[(dv.index > lo) & (dv.index <= hi)].sum()))
            yld.append(dps[-1] / px.iloc[-1] if px.iloc[-1] > 0 else np.nan)
        if not dps:
            continue
        n = 0   # 연속 지급 연수 (동결·삭감 해도 지급했으면 센다)
        while n < len(dps) and dps[n] > 0:
            n += 1
        out[t] = {"dps_fy": dps[0], "div_yield": yld[0],
                  "div_yield_5y": float(np.mean(yld[:5])) if len(yld) >= 5 else np.nan,
                  "div_growth_years": n,
                  "div_spike": any(a > 5 * b > 0 for a, b in zip(dps, dps[1:])), **_div_history(dps, yld, n)}
    return pd.DataFrame.from_dict(out, orient="index", columns=cols).reindex(div_m.columns).rename_axis("ticker")
