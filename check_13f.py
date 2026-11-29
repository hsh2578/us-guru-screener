"""대가 펀드의 실제 보유 종목(SEC 13F)이 그 대가 전략의 어느 조건에서 떨어지는지 진단한다.

    python check_13f.py          # 최신 13F 를 받아(펀드당 파일 2개) data/f13/holdings.csv 에 두고 진단 출력
    python check_13f.py --cached # 받아 둔 holdings.csv 로 진단만

13F 는 '지금 보유 중'(대개 몇 년 전에 산) 종목이고 스크리너는 '지금 가격에 살 만한' 종목을 찾는다.
가격 조건 탈락은 정상이다. 품질 조건이 실제 보유 종목을 체계적으로 떨어뜨리면 조건을 의심한다."""
import argparse
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

from strategies import BY_ID, mask

DATA = Path(__file__).parent / "data"
OUT = DATA / "f13" / "holdings.csv"
# 펀드 → (SEC CIK, 대조할 전략들). 버핏·멍거의 금융주는 '금융 우량주' 전략에서 본다
FUNDS = {"buffett": (1067983, ["buffett", "fin_quality"]), "ackman": (1336528, ["ackman"]),
         "munger": (783412, ["munger", "fin_quality"]), "wood": (1697748, ["wood"]),
         "sacerdote": (1387322, ["sacerdote"]), "welling": (1559771, ["welling"]),
         "greenberg": (1553733, ["greenberg", "fin_quality"])}
# 13F 발행사 이름이 약어라 이름으로 못 찾는 종목 (CUSIP → 티커)
CUSIP = {"11271J107": "BN", "812215200": "SEG", "060505104": "BAC", "674599105": "OXY", "615369105": "MCO",
         "829933100": "SIRI", "92343E102": "VRSN", "02005N100": "ALLY", "546347105": "LPX", "55616P104": "M",
         "23331A109": "DHI", "G4705A100": "ICLR", "68268W103": "OMF", "363576109": "AJG", "216648501": "COO",
         "601137102": "MRP", "31620R303": "FNF", "57636Q104": "MA", "038222105": "AMAT", "571903202": "MAR",
         "743315103": "PGR", "882508104": "TXN", "98585X104": "YETI", "74164F103": "PRIM", "73642K106": "PTLO"}
STOP = (r"\b(INC|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|PLC|HOLDINGS?|GROUP|NV|SA|AG|LP|L\s*P|CL\s*[A-C]|CLASS\s*[A-C]"
        r"|NEW|DEL|THE|COM|SHS|ORD|ADR|SPONSORED|TR|TRUST|INTL|INTERNATIONAL|ETF)\b")


def _norm(s) -> str:
    return re.sub(r"\s+", " ", re.sub(STOP, " ", re.sub(r"[^A-Z0-9 ]", " ", str(s).upper()))).strip()


def fetch(ua: str) -> pd.DataFrame:
    """펀드별 최신 13F-HR 정보표 → (fund, report, issuer, cusip, value). 풋·콜 옵션 행은 뺀다."""
    get = lambda url: (time.sleep(0.25), requests.get(url, headers={"User-Agent": ua}, timeout=60))[1]
    rows = []
    for fund, (cik, _) in FUNDS.items():
        f = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
        i = next(k for k, frm in enumerate(f["form"]) if frm == "13F-HR")
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{f['accessionNumber'][i].replace('-', '')}/"
        items = get(base + "index.json").json()["directory"]["item"]
        xml = next(x["name"] for x in items if x["name"].lower().endswith(".xml") and "primary_doc" not in x["name"].lower())
        root = ET.fromstring(get(base + xml).content)
        ns = {"n": root.tag.split("}")[0].strip("{")}
        for it in root.findall("n:infoTable", ns):
            if it.find("n:putCall", ns) is not None:
                continue
            g = lambda t: it.findtext(f"n:{t}", namespaces=ns)
            rows.append((fund, f["reportDate"][i], g("nameOfIssuer"), g("cusip"), float(g("value") or 0)))
    h = pd.DataFrame(rows, columns=["fund", "report", "issuer", "cusip", "value"])
    return h.groupby(["fund", "report", "issuer", "cusip"], as_index=False).value.sum()


def map_tickers(h: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """CUSIP 대응표 → 정규화한 이름 완전 일치 → 앞 두 단어 일치 순으로 티커를 붙인다."""
    comp = comp.assign(k=comp.name.map(_norm))
    comp["k2"] = comp.k.str.split().str[:2].str.join(" ")
    full = comp.drop_duplicates("k").set_index("k").ticker
    two = comp.drop_duplicates("k2", keep=False).set_index("k2").ticker
    k = h.issuer.map(_norm)
    h = h.assign(ticker=h.cusip.map(CUSIP))
    h["ticker"] = h.ticker.fillna(k.map(full)).fillna(k.str.split().str[:2].str.join(" ").map(two))
    return h


def diagnose(m: pd.DataFrame, h: pd.DataFrame, strategies: list) -> pd.DataFrame:
    """보유 종목(ticker, w)마다: 전략 하나라도 통과하면 '통과(전략 id)', 아니면 첫 전략에서 처음 떨어진 조건 이름."""
    out = []
    for _, r in h[h.ticker.notna()].iterrows():
        t = r.ticker
        if t not in m.index or not bool(m.at[t, "universe"]):
            out.append((t, r.w, "유니버스 밖"))
            continue
        row = m.loc[[t]]
        passed = [s.id for s in strategies if all(mask(row, c).iloc[0] for c in s.conds)]
        if passed:
            out.append((t, r.w, f"통과({passed[0]})"))
        else:
            first = next(c.label for c in strategies[0].conds if not mask(row, c).iloc[0])
            out.append((t, r.w, first))
    return pd.DataFrame(out, columns=["ticker", "w", "result"])


def main(cached: bool = False, min_weight: float = 0.01):
    if cached and OUT.exists():
        h = pd.read_csv(OUT)
    else:
        from collect import load_env
        load_env()
        h = map_tickers(fetch(os.environ["SEC_USER_AGENT"]), pd.read_parquet(DATA / "companies.parquet"))
        OUT.parent.mkdir(parents=True, exist_ok=True)
        h.to_csv(OUT, index=False, encoding="utf-8")
    m = pd.read_parquet(DATA / "metrics.parquet")
    h["w"] = h.value / h.groupby("fund").value.transform("sum")
    for fund, g in h.groupby("fund"):
        strategies = [BY_ID[s] for s in FUNDS[fund][1]]
        d = diagnose(m, g[g.w >= min_weight].drop_duplicates("ticker"), strategies)
        ok = d.result.str.startswith("통과")
        print(f"\n== {fund} ({g.report.iloc[0]}) — 비중 {min_weight:.0%} 이상 {len(d)}종목, 필터 통과 {ok.sum()} (비중 {d.w[ok].sum():.0%})")
        for lb, w in d[~ok].groupby("result").w.sum().sort_values(ascending=False).items():
            print(f"   {w:6.1%}  {lb}")
        print("   " + " | ".join(f"{t}:{res}" for t, res in zip(d.ticker, d.result)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true", help="받아 둔 data/f13/holdings.csv 로 진단만")
    main(ap.parse_args().cached)
