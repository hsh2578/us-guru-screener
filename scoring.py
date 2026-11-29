"""점수 전략 엔진 — 하드 필터(strategies.evaluate) → 유니버스 백분위 → 가중 평균 → 업종 상한 → 상위 N.
가중치·임계값은 모두 설계값 [설계값 · 백테스트 미검증]."""
import numpy as np
import pandas as pd

from metrics import _pct as _rank_in
from strategies import Badge, Factor, evaluate, mask   # noqa: F401 (Factor·Badge 재노출)

WEIGHTS_NOTE = "[설계값 · 백테스트 미검증]"


def percentiles(m: pd.DataFrame, f: Factor, min_peers: int = 5) -> pd.Series:
    """지표 f 의 백분위(높을수록 좋음). 모집단 = 유니버스. 업종 중립이면 SIC 2자리 안에서, 업종 종목 < min_peers 면 유니버스 기준."""
    x = m[f.metric].astype(float)
    x = x if f.higher_better else -x
    pop = m.universe.fillna(False).astype(bool)
    out = _rank_in(x, pop)
    if f.sector_neutral:
        sec = m.sic.astype("Float64") // 100
        for k, idx in m.groupby(sec, dropna=True).groups.items():
            p = pop[idx] & x[idx].notna()
            if p.sum() >= min_peers:
                out[idx] = _rank_in(x[idx], p)
    return out


def _block_pass(m: pd.DataFrame, s, min_peers: int) -> pd.Series:
    """축(block)별 가중 평균 백분위를 유니버스 안에서 다시 백분위로 → 모든 축이 block_floor 초과인지."""
    pop = m.universe.fillna(False).astype(bool)
    ok = pd.Series(True, index=m.index)
    for blk in dict.fromkeys(f.block for f in s.factors):
        fs = [f for f in s.factors if f.block == blk]
        p = pd.concat([percentiles(m, f, min_peers) * f.weight for f in fs], axis=1)
        w = pd.concat([percentiles(m, f, min_peers).notna() * f.weight for f in fs], axis=1).sum(axis=1)
        avg = p.sum(axis=1, min_count=1) / w.where(w > 0)
        ok &= (_rank_in(avg, pop) > s.block_floor).fillna(False)
    return ok


def score(m: pd.DataFrame, s, top_n: int = 30, sector_cap: float = 0.3, min_cov: float = 0.7, min_peers: int = 5) -> dict:
    res = evaluate(m, s)
    passed = res["rows"]
    if s.block_floor is not None:
        keep = _block_pass(m, s, min_peers)[passed.index]
        passed = passed[keep]
        lab = "상위 1/3" if abs(s.block_floor - 200 / 3) < 0.1 else f"상위 {100 - s.block_floor:.0f}%"
        res = {**res, "rows": passed, "funnel": res["funnel"] + [(f"모든 축 {lab}", len(passed))]}
    total = sum(f.weight for f in s.factors)
    pcts = pd.DataFrame({f.metric + f"#{i}": percentiles(m, f, min_peers)[passed.index] for i, f in enumerate(s.factors)},
                        index=passed.index)
    w = pd.Series([f.weight for f in s.factors], index=pcts.columns)
    avail = pcts.notna().mul(w, axis=1).sum(axis=1)
    cov = avail / total if total else avail * 0
    sc = (pcts.fillna(0).mul(w, axis=1).sum(axis=1) / avail.where(avail > 0)).round(1)
    ok = cov >= min_cov - 1e-9
    rows = passed[ok].assign(score=sc[ok], partial=(cov[ok] < 1 - 1e-9))
    rows = rows.sort_values(["score", "mcap"], ascending=[False, False], kind="stable")
    ratio = getattr(s, "sector_cap", sector_cap)
    cap, used, keep = (int(np.floor(ratio * top_n)) if ratio else top_n), {}, []
    ind = rows["ind"] if "ind" in rows else pd.Series(None, index=rows.index, dtype=object)
    for t, sic, i in zip(rows.index, rows.sic, ind):
        # 넓은 산업(Fama-French 12)이 있으면 그것, 없으면 SIC 앞 2자리, SIC 도 없으면 각자 고유 그룹
        g = ("ind", i) if isinstance(i, str) else ("sic", sic // 100) if pd.notna(sic) else ("t", t)
        if used.get(g, 0) >= cap:
            continue
        used[g] = used.get(g, 0) + 1
        keep.append(t)
        if len(keep) == top_n:
            break
    top = rows.loc[keep].copy()
    top["rank"] = range(1, len(top) + 1)
    bmask = [(b.label, pd.concat([mask(top, c) for c in b.conds], axis=1).all(axis=1)) for b in s.badges]
    acc = top.accrual_flag.fillna(False).astype(bool) if "accrual_flag" in top else pd.Series(False, index=top.index)
    top["badges"] = [[lb for lb, mk in bmask if mk[t]] + (["부분 데이터"] if top.at[t, "partial"] else [])
                     + (["발생액 주의"] if acc[t] else []) for t in top.index]
    return {**res, "rows": top, "n_pass": len(passed), "n_scored": int(ok.sum()), "n_insufficient": int((~ok).sum())}
