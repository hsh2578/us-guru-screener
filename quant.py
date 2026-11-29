"""순위형 전략 — 마법공식(그린블라트). 원전 그대로 이익수익률 순위 + 자본수익률 순위의 합으로 상위 30."""
import pandas as pd

from strategies import Cond as C, Strategy, evaluate

TOP_N = 30

QUANT = [
    Strategy("magic", "마법공식", "quant", "좋은 기업(높은 자본수익률)을 싼 가격(높은 이익수익률)에 — 조엘 그린블라트", [
        C("금융 제외", "is_fin", "false"), C("유틸리티 제외", "is_util", "false"),
        C("시가총액 ≥ $500M", "mcap", ">=", 500e6), C("이익수익률 계산 가능", "ey_ev", "present"),
        C("자본수익률 계산 가능", "roc_magic", "present"),
        C("직전 2개 회계연도 영업흑자 (일회성 이익 제외)", "op_pos2", "true")],
        [("ey_ev", "이익수익률"), ("roc_magic", "자본수익률")], universe="universe",
        source="『주식시장을 이기는 작은 책』(조엘 그린블라트) — 이익수익률 EBIT/EV, 자본수익률 EBIT/(순운전자본+유형자산)",
        diffs=["그린블라트는 '여유 현금' 정의를 공개하지 않았다. 여기서는 현금·단기투자 전액을 EV 에서 뺀다.",
               "원전 유니버스는 시가총액 $50M 이상 3,500개. 여기서는 $500M 이상.",
               "직전 2개 회계연도 영업흑자 조건을 더했다 — 일회성 이익(바이오 우선심사권 매각 등)으로 이익수익률이 튀는 종목 방지."],
        kind="rank"),
]


def rank(m: pd.DataFrame, s: Strategy) -> dict:
    res = evaluate(m, s)
    rows = res["rows"].copy()
    ey = rows.ey_ev.rank(ascending=False, method="min")
    roc = rows.roc_magic.rank(ascending=False, method="min")
    rows["score"] = ey + roc                                      # 낮을수록 좋다 (원전 그대로 두 순위의 합)
    rows = rows.sort_values(["score", "ey_ev"], ascending=[True, False])
    n = TOP_N
    rows = rows.head(n)
    res["rows"] = rows
    res["funnel"] = res["funnel"] + [(f"상위 {n}", len(rows))]
    return res
