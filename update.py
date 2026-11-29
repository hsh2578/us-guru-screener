"""전체 갱신 진입점: python update.py
EDGAR 수집 → 분기·재무상태표·연간 표 → 주가·배당 → 지표 표 → 15개 전략 + 턴어라운드 2개 → data/site.json
기준일 재현: python update.py --as-of 2026-10-09  (그날까지 접수된 공시·그날 종가만 → data/site_2026-10-09.json)"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import collect
import prices
import fundamentals
import metrics
from fundamentals import attach_balance, annual, balance, crypto_gl, latest_shares, quarterly, snapshot
from quant import QUANT, rank
from scoring import WEIGHTS_NOTE, score
from strategies import STRATEGIES, evaluate
from screens import CONFIG, checks, grade, part1, part2

DATA = Path(__file__).parent / "data"
# 영상(26.10.5 기준) 깔때기 — 단계 순서에 맞춘 비교값(None = 영상에 없는 단계)
VIDEO = {"part1": [6049, None, 341, 96, 70, 43], "part2": [6100, None, 2953, 521, 27, 22]}
# 영상 슬라이드 54·58 의 최종 종목 — 조건 재현 검증용
VIDEO_PICKS = {
    "part1": ("SITM J SMTC EVC UPST PRAA COMP ELF VCYT KNTK INVX SYM SM CDNA HNI LFST CNR RIG CLOV PATH RDNT LYFT CRC "
              "GVA RUN DCH RXO LAUR VSAT SHOO SHAK DNOW TALO CSGP HUBS CHRD TEX PCOR HP NX BLCO OPY MNR").split(),
    "part2": "AEHR U FSLY STLN XMTR NTRA GKOS RBRK BRZE SNOW IRTC QXO BKSY MP CSTL TE SPCX PL EVLV RBLX LASR TTAN".split()}
OUT_COLS = ["cik", "ticker", "name", "exchange", "sic", "sic_desc", "market_cap", "rev_ttm", "rev_cagr", "rev_cagr_years",
            "rev_yoy_q", "turn_op", "turn_ebitda", "loss_q_8", "profit_run", "acq_3y", "crypto_gl_q", "op_income_q", "ebitda_q", "adj_ebitda_q", "adj_op_margin_q", "sbc_ratio",
            "ocf_ttm", "ps", "pos_52w", "ret_6m", "rs", "breakeven_q", "breakeven_margin_q", "breakeven_at", "last_end", "op_income_8q", "ends_8q"]


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if x is None or x is pd.NA or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return None
    if isinstance(x, np.floating):
        return float(x)
    return x


def _as_of(snap):
    """대표 기준일 = 최신 공시 종목들의 최근 분기말 최빈값. 가장 늦은 분기말은 따로."""
    e = snap.loc[~snap.stale.astype(bool), "last_end"]
    return {"data_as_of": e.mode().max(), "latest_quarter_end_max": e.max()}


GROUPS = [("guru", "대가 전략"), ("income", "배당·성장"), ("quant", "퀀트 전략"), ("turnaround", "턴어라운드")]
TURN = {1: ("turn1", "턴어라운드 · 흑자전환", "적자에 시달리다 이익을 내기 시작한 종목 (일회성 비용 제외 기준)"),
        2: ("turn2", "턴어라운드 · 흑전 임박", "고성장 중인 적자 기업 중 GAAP 흑자전환이 가까운 종목")}
TURN_SOURCE = "체슬리TV 「별주부전」 영상(26.10.10) 조건 + 실무 보정(일회성 비용·계절성·코인 손익 제외, 확인/관찰 등급)"


def _strategy_entry(s, res) -> dict:
    rows = res["rows"]
    e = {"name": s.name, "desc": s.desc, "group": s.group, "source": s.source, "diffs": s.diffs, "kind": s.kind,
         "chips": [{"label": label, "remaining": n} for label, n in res["funnel"]],
         "universe": res["funnel"][0][1], "count": len(rows), "cols": [list(c) for c in s.cols], "rows": list(rows.index),
         "factors": [{"metric": f.metric, "label": f.label, "weight": f.weight, "higher_better": f.higher_better,
                      "sector_neutral": f.sector_neutral} for f in s.factors],
         "n_pass": res.get("n_pass", len(rows)), "n_scored": res.get("n_scored", len(rows)),
         "n_insufficient": res.get("n_insufficient", 0), "weights_note": WEIGHTS_NOTE,
         "sector_cap": getattr(s, "sector_cap", None) if s.kind == "score" else None}
    if "score" in rows:
        e["scores"] = rows.score.to_dict()
    badges = rows.badges if "badges" in rows else pd.Series([[]] * len(rows), index=rows.index)
    e["ranked"] = [{"t": t, "rank": k + 1, "score": rows.score[t] if "score" in rows else None, "badges": list(badges[t])}
                   for k, t in enumerate(rows.index)]
    return e


def build_site(m: pd.DataFrame, turn: dict, meta: dict, strategies=None) -> dict:
    """site.json 본문. turn = {sid: {"strategy": 전략 항목, "records": {ticker: 턴어라운드 행}}}."""
    strategies = STRATEGIES + QUANT if strategies is None else strategies
    out, results = {"meta": meta, "groups": [], "strategies": {}, "stocks": {}}, {}
    passes, cols = defaultdict(list), {}
    for s in strategies:
        res = rank(m, s) if s.kind == "rank" else score(m, s) if s.kind == "score" else evaluate(m, s)
        results[s.id], cols[s.id] = res, [c for c, _ in s.cols] + [f.metric for f in s.factors]
        out["strategies"][s.id] = _strategy_entry(s, res)
        for t in res["rows"].index:
            passes[t].append(s.id)
    for sid, tr in turn.items():
        out["strategies"][sid] = tr["strategy"]
        for t in tr["strategy"]["rows"]:
            passes[t].append(sid)
    for t, ps in passes.items():
        r = m.loc[t] if t in m.index else None
        keys = sorted({k for sid in ps for k in cols.get(sid, [])} | {"div_spike"})
        base = {k: (r[k] if r is not None else None) for k in ("name", "sic", "sic_desc", "close", "chg_1d", "mcap")}
        out["stocks"][t] = {**base, "m": {k: r[k] for k in keys} if r is not None else {}, "passes": ps,
                            "checks": {sid: res["checks"][t] for sid, res in results.items() if t in res["checks"]},
                            "turn": {sid: tr["records"][t] for sid, tr in turn.items() if t in tr["records"]}}
    for gid, title in GROUPS:
        ids = [sid for sid, e in out["strategies"].items() if e["group"] == gid]
        if ids:
            out["groups"].append({"id": gid, "title": title, "strategies": ids})
    return out


def _turnaround(snap) -> dict:
    out = {}
    for part, fn in ((1, part1), (2, part2)):
        sid, name, desc = TURN[part]
        res, funnel = fn(snap)
        res = res.assign(grade=grade(res, part))
        print(f"  {name}: {len(res)}개 (확인 {(res.grade == '확인').sum()} · 관찰 {(res.grade != '확인').sum()})")
        video = VIDEO_PICKS[f"part{part}"]   # 참고용 — 기본 조건은 영상 재현에서 벗어나 있다
        print(f"    영상(26.10) 종목 {len(set(video) & set(res.ticker))}/{len(video)} 포함 · 단계 수 "
              + " → ".join(str(n) for _, n in funnel) + " (영상 " + " → ".join(str(v or "-") for v in VIDEO[f"part{part}"]) + ")")
        recs = {}
        for rec, (_, r) in zip(res[OUT_COLS + ["grade"]].to_dict("records"), res.iterrows()):
            recs[r.ticker] = {**rec, "checks": checks(r, part)}
        out[sid] = {"strategy": {"name": name, "desc": desc, "group": "turnaround", "source": TURN_SOURCE, "diffs": [],
                                 "kind": "turnaround", "chips": [{"label": n, "remaining": c} for n, c in funnel],
                                 "universe": funnel[0][1], "count": len(res), "cols": [], "rows": list(res.ticker)},
                    "records": recs}
    return out


def _step(msg, t0):
    print(f"[{time.time() - t0:6.0f}s] {msg}")


PRICE_CACHE = DATA / "price_cache"   # --offline: 다운로드 없이 지표·전략만 다시 계산 (정의 조정용)


def _prices(fresh, comp, ann, as_of, offline):
    names = ["px", "close_m", "div_m", "splits_m"]
    if offline and as_of is not None:   # 캐시는 최근 온라인 실행 주가 — 과거 기준일 재현에 미래 가격이 섞인다
        raise SystemExit("--as-of 와 --offline 은 함께 쓸 수 없습니다 (가격 캐시는 최근 실행 기준)")
    if offline:   # 옛 캐시에 없는 새 가격 열·분할 표는 결측·빈 표로 (다음 온라인 실행 때 생긴다)
        px, close_m, div_m = (pd.read_parquet(PRICE_CACHE / f"{n}.parquet") for n in names[:3])
        sp = PRICE_CACHE / "splits_m.parquet"
        spl = pd.read_parquet(sp) if sp.exists() else pd.DataFrame()
        return [px.reindex(columns=list(dict.fromkeys([*px.columns, *prices.COLS]))), close_m, div_m, spl]
    px = prices.fetch(fresh, end=as_of)
    close_m, div_m, spl = prices.fetch_monthly(fresh, end=as_of)
    out = [px, close_m, div_m, spl]
    if as_of is None:
        PRICE_CACHE.mkdir(exist_ok=True)
        for n, d in zip(names, out):
            if d is not None:
                d.to_parquet(PRICE_CACHE / f"{n}.parquet")
    return out


def _split_events_for(ev: pd.DataFrame, foreign: set) -> pd.DataFrame:
    """야후는 ADR 비율 변경도 분할로 기록한다 — 20-F 본국 주식 EPS 는 그대로라 연간 보고 외국 기업은 뺀다."""
    return ev[~ev.cik.isin(foreign)].reset_index(drop=True)


def _spy_regime(skip: bool) -> str:
    """오닐 M — SPY 종가가 200일선 위면 상승장. 캐시 실행(skip)은 지난 온라인 실행 값, 없으면 알 수 없음."""
    cache = PRICE_CACHE / "spy_regime.txt"
    if skip:
        return cache.read_text(encoding="utf-8").strip() if cache.exists() else "알 수 없음"
    try:
        import yfinance as yf
        c = yf.download("SPY", period="1y", progress=False, auto_adjust=True)["Close"]
        r = prices.spy_regime(c.squeeze() if hasattr(c, "squeeze") else c)
        PRICE_CACHE.mkdir(exist_ok=True)
        cache.write_text(r, encoding="utf-8")
        return r
    except Exception as e:   # 네트워크 실패는 국면 표시만 포기
        print(f"  SPY 국면 실패: {e}")
        return "알 수 없음"


def main(as_of=None, offline=False):
    t0 = time.time()
    tag = "" if as_of is None else f"_{as_of:%Y-%m-%d}"   # 기준일 재현은 평소 결과 파일을 덮어쓰지 않는다
    _step("EDGAR 수집", t0)
    sources = collect.main()
    facts = pd.read_parquet(DATA / "facts.parquet")
    comp = pd.read_parquet(DATA / "companies.parquet")
    if as_of is not None:
        facts = facts[facts.filed <= as_of]
    facts = prices.fx_to_usd(facts, DATA / "fx.parquet")   # 외국 기업 현지 통화 → 달러
    _step(f"재무 정리 (facts {len(facts):,}행)", t0)
    # 정의 조정용 --offline: 저장된 표를 쓰고, 지운 표만 다시 만든다 (분기 10분, 재무상태표·연간 각 20초)
    built = {}
    for name, fn in (("quarterly", quarterly), ("balance", balance), ("annual", annual)):
        path = DATA / f"{name}{tag}.parquet"
        if offline and path.exists():
            built[name] = pd.read_parquet(path)
        else:
            built[name] = fn(facts)
            built[name].to_parquet(path)
    q, bal, ann = built["quarterly"], built["balance"], built["annual"]
    ann_full = attach_balance(ann, bal)   # 10년 ROIC·자본 이력용 (연간 + 회계연도 말 재무상태표)
    today = as_of if as_of is not None else pd.Timestamp.today().normalize()
    shares = latest_shares(facts)
    snap = snapshot(q[~q.annual_basis], today, CONFIG["cagr_years"], CONFIG["stale_days"],
                    cagr_fallback=CONFIG["cagr_fallback"]).merge(comp, on="cik", how="inner")
    snap["shares"] = snap.cik.map(shares)
    snap["crypto_gl_q"] = snap.cik.map(crypto_gl(facts[facts.end >= today - pd.Timedelta(days=200)]))   # 오래된 값은 쓰지 않는다
    fresh = snap.loc[~snap.stale, "ticker"].tolist()
    last = q.groupby("cik").agg(end=("end", "max"), ab=("annual_basis", "last"))
    ab_ciks = last.index[last.ab & ((today - last.end).dt.days <= metrics.METRIC_CFG["stale_days_annual"])]
    foreign = comp.loc[comp.cik.isin(ab_ciks), "ticker"].tolist()   # 연간 보고 외국 기업 — 턴어라운드엔 안 쓰고 대가 전략에만
    fresh = list(dict.fromkeys(fresh + foreign))
    _step(f"주가 일봉·월봉·배당 ({len(fresh)}종목{', 캐시' if offline else ''})", t0)
    px, close_m, div_m, spl = _prices(fresh, comp, ann, as_of, offline)
    # 분할 보정: 분할 전 공시의 주당 값·주식 수를 맞춘 뒤, 분할 종목만 분기·연간·주식 수를 다시 만든다 (AAPL·NVDA·CMG)
    ev = prices.split_events(spl).merge(comp[["ticker", "cik"]].drop_duplicates("ticker"), on="ticker")[["cik", "date", "ratio"]]
    ev = _split_events_for(ev, set(last.index[last.ab]))
    if len(ev):
        ciks = set(ev.cik)
        fa = fundamentals.split_adjust_facts(facts[facts.cik.isin(ciks)], ev)
        q = pd.concat([q[~q.cik.isin(ciks)], quarterly(fa)], ignore_index=True).sort_values(["cik", "end"]).reset_index(drop=True)
        ann = pd.concat([ann[~ann.cik.isin(ciks)], annual(fa)], ignore_index=True).sort_values(["cik", "fy_end"]).reset_index(drop=True)
        ann_full = attach_balance(ann, bal)
        shares = shares.copy()
        shares.update(latest_shares(fa))
        print(f"  분할 보정 {len(ciks)}개사")
    fy_t = comp.set_index("ticker").cik.map(ann.groupby("cik").fy_end.max())
    divs = prices.fy_dividends(close_m, div_m, fy_t[~fy_t.index.duplicated()])

    snap = snap.join(px, on="ticker")
    snap["market_cap"] = snap.shares * snap.close
    snap["ps"] = snap.market_cap / snap.rev_ttm.where(snap.rev_ttm > 0)                 # 표시용 밸류에이션
    snap["rs"] = (snap.ret_6m.rank(pct=True) * 99).round()                               # 6개월 수익률 백분위(1~99), IBD RS 축소판
    snap.to_parquet(DATA / f"snapshot{tag}.parquet")

    _step("지표 표·전략", t0)
    mcap_alt = prices.yahoo_mcap(foreign, DATA / "yahoo_mcap.parquet") if as_of is None else None
    px = px.join(prices.ret_months(close_m, 36), how="left") if len(close_m) else px
    m = metrics.build(q, bal, ann_full, px, divs, comp, shares, today, mcap_alt=mcap_alt, close_m=close_m)
    if as_of is None:   # 야후 재무제표는 과거 시점 재현이 안 된다 → 평소 실행에서만
        miss = m.index[m.universe & m.fcf.isna()].tolist()
        _step(f"야후 FCF 보조 ({len(miss)}종목)", t0)
        m = metrics.fill_fcf(m, prices.yahoo_fcf(miss, DATA / "yahoo_fcf.parquet"))
    m.to_parquet(DATA / f"metrics{tag}.parquet")
    print(f"  공통 유니버스 {int(m.universe.sum())}종목")
    meta = {"generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), **_as_of(snap), "as_of": as_of,
            "sources": sources, "spy_regime": _spy_regime(offline) if as_of is None else "알 수 없음",
            "definitions": [{"name": n, "def": d} for n, d in metrics.DEFINITIONS]}
    site = build_site(m, _turnaround(snap), meta)
    for sid, e in site["strategies"].items():
        zero = next((c["label"] for c in e["chips"] if c["remaining"] == 0), None)
        print(f"  {e['name']:<22} 통과 {e.get('n_pass', e['count']):>4} · 점수 {e.get('n_scored', e['count']):>4}"
              f" · 데이터 부족 {e.get('n_insufficient', 0):>3} · 표시 {e['count']:>3}" + (f"  (0개가 되는 칩: {zero})" if zero else ""))
    body = json.dumps(_clean(site), ensure_ascii=False, allow_nan=False)
    (DATA / f"site{tag}.json").write_text(body, encoding="utf-8")
    if as_of is None:   # 실행마다 날짜별 사본 — 나중에 '그때 걸린 종목이 어떻게 됐나'를 생존 편향 없이 볼 수 있다
        (DATA / "history").mkdir(exist_ok=True)
        (DATA / "history" / f"site_{pd.Timestamp.today():%Y-%m-%d}.json").write_text(body, encoding="utf-8")
    _step("완료 → python -m http.server 8000 후 http://localhost:8000/", t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", type=pd.Timestamp, help="YYYY-MM-DD — 그날 기준으로 재현")
    ap.add_argument("--offline", action="store_true", help="주가는 지난 실행 캐시로 (지표 정의 조정용)")
    a = ap.parse_args()
    main(a.as_of, a.offline)
