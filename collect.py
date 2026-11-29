"""SEC EDGAR bulk 수집 → data/facts.parquet(long), data/companies.parquet
실행: python collect.py   (보통은 update.py 가 부른다)"""
import json
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests


DATA = Path(__file__).parent / "data"
FACTS_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
SUBS_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
EXCHANGES = {"Nasdaq", "NYSE", "NYSE American", "CBOE"}   # OTC 제외
MIN_END = "2011-01-01"   # 그레이엄 EPS 10년 성장률·3년 평균용

USD_TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "RegulatedAndUnregulatedOperatingRevenue", "RegulatedOperatingRevenue",   # 전력·가스
                "Revenue", "RevenueFromContractsWithCustomers",   # IFRS (외국 기업 20-F·40-F)
                "SalesRevenueGoodsNet",   # 2017 이전 KO·JNJ 등 총매출 — 다른 태그가 없는 기간만
                "FoodAndBeverageRevenue",   # 외식업 (CMG 2016 이전)
                "RevenuesExcludingInterestAndDividends"],   # 자산운용 (옛 BlackRock)
    "op_income": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
           "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortisationExpense",
           "AdjustmentsForDepreciationAndAmortisationExpense"],
    "dep": ["Depreciation"],   # 합산 태그(da)가 없는 회사용: dep + amort
    "amort": ["AmortizationOfIntangibleAssets"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",   # MUR: 계속영업 태그만 보고
            "CashFlowsFromUsedInOperatingActivities"],
    "net_income": ["NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent", "ProfitLoss"],
    # 중단영업손익 — 순이익(지배주주)에서 빼 계속영업 기준으로 (ZD 2026Q2 사업 매각이익 $6.2억).
    # 계속영업이익 태그(IncomeLossFromContinuingOperations)는 비지배지분 몫이 섞여 쓰지 않는다
    "disc_ops": ["IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
                 "IncomeLossFromDiscontinuedOperationsNetOfTax"],
    # 일회성 비용 — 영업이익에서 되돌려 '진짜 흑전'을 가린다 (fundamentals.quarterly 의 special)
    "imp_gw": ["GoodwillImpairmentLoss"], "imp_asset": ["AssetImpairmentCharges"],
    "imp_ll": ["ImpairmentOfLongLivedAssetsHeldForUse"], "imp_sale": ["ImpairmentOfLongLivedAssetsToBeDisposedOf"],
    "imp_oil": ["ImpairmentOfOilAndGasProperties"], "imp_intang": ["ImpairmentOfIntangibleAssetsExcludingGoodwill"],
    "restr": ["RestructuringCharges"], "acq": ["BusinessCombinationAcquisitionRelatedCosts"],
    "acq_cash": ["PaymentsToAcquireBusinessesNetOfCashAcquired"],   # 인수 지출 — 매출 성장이 인수에서 왔는지 표시용
    "gross_profit": ["GrossProfit"],
    # 매출 태그가 없는 은행·BDC 의 매출 대용 (WSBC·LADR: 이자·배당수익, GAIN·HTGC: 총투자수익) — fundamentals.quarterly 에서 매출 결측만 채운다
    "rev_fin": ["RevenuesNetOfInterestExpense", "InterestAndDividendIncomeOperating", "GrossInvestmentIncomeOperating"],
    "rnd": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
            "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost"],   # 세서도트 'R&D 지출 > 10%' 
    "cost_rev": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices",
                 "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
                 "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization",
                 "CostOfServicesExcludingDepreciationDepletionAndAmortization", "CostOfGoodsSoldAndServicesSold",
                 "CostOfRevenueExcludingDepreciationDepletionAndAmortization", "CostOfSales"],
    "int_exp": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "FinanceCosts"],
    "nii": ["NetInvestmentIncome"],   # BDC 의 영업이익 대용 (ARCC·GAIN·HTGC)
    "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
               "ProfitLossBeforeTax"],
    # CAPEX: 실데이터에서 FCF 결측 502개사(유니버스)가 아래 태그를 쓴다 (2026-11-26 확인)
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements", "PaymentsToAcquireOtherPropertyPlantAndEquipment",
              "PaymentsToAcquireOtherProductiveAssets", "PaymentsToAcquireOilAndGasPropertyAndEquipment",
              "PaymentsToAcquireOilAndGasProperty", "PaymentsToAcquireMachineryAndEquipment",
              "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"],
}
ALL_USD = [t for tags in USD_TAGS.values() for t in tags]
# 재무상태표 시점 값 (start 없음). 후보는 우선순위 순 — fundamentals.balance 가 커버리지 순으로 고른다
INSTANT_TAGS = {
    "assets": ["Assets"], "assets_cur": ["AssetsCurrent", "CurrentAssets"], "liab_cur": ["LiabilitiesCurrent", "CurrentLiabilities"],
    "liab": ["Liabilities"], "liab_eq": ["LiabilitiesAndStockholdersEquity", "EquityAndLiabilities"],
    "equity": ["StockholdersEquity", "EquityAttributableToOwnersOfParent"],
    "equity_total": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "Equity"],
    "lt_debt": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermNotesPayable",
                "SeniorNotes", "ConvertibleNotesPayable", "LongTermDebt", "LongtermBorrowings"],
    "st_debt": ["LongTermDebtCurrent", "DebtCurrent", "ShortTermBorrowings", "CommercialPaper",
                "LongTermDebtAndCapitalLeaseObligationsCurrent", "ShorttermBorrowings", "CurrentPortionOfLongtermBorrowings"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
             "CashAndCashEquivalents"],
    "st_inv": ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
    "inventory": ["InventoryNet", "Inventories"],
    "ppe": ["PropertyPlantAndEquipmentNet",
            "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
            "PropertyPlantAndEquipment"],
    "preferred": ["PreferredStockValue", "PreferredStockValueOutstanding"], "nci": ["MinorityInterest", "NoncontrollingInterests"],
    # 장·단기 차입금 태그가 없는 회사(은행 차입·신용한도·전환사채)의 이자부채 — metrics 에서 lt/st 가 둘 다 없을 때만
    "debt_alt": ["OtherBorrowings", "AdvancesFromFederalHomeLoanBanks", "FederalHomeLoanBankAdvances", "LongTermLineOfCredit",
                 "LineOfCredit", "SubordinatedDebt", "ConvertibleDebtNoncurrent", "SeniorLongTermNotes", "SecuredDebt",
                 "UnsecuredDebt", "OtherLongTermDebtNoncurrent", "Borrowings"],
}
ALL_INSTANT = [t for tags in INSTANT_TAGS.values() for t in tags]
PER_SHARE_TAGS = {"eps_dil": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted",
                              # MLP: 주당이익 대신 LP 단위당 순이익 (CQP·AB)
                              "NetIncomeLossNetOfTaxPerOutstandingLimitedPartnershipUnitDiluted",
                              "NetIncomeLossPerOutstandingLimitedPartnershipAndGeneralPartnershipUnitBasicAndDiluted",
                              "NetIncomeLossPerOutstandingLimitedPartnershipUnitBasicAndDilutedNetOfTax",
                              "NetIncomeLossPerOutstandingLimitedPartnershipUnitDilutedNetOfTax",
                              "DilutedEarningsLossPerShare"],
                  "eps_basic": ["EarningsPerShareBasic", "EarningsPerShareBasicAndDiluted", "BasicEarningsLossPerShare"],
                  "eps_cont": ["IncomeLossFromContinuingOperationsPerDilutedShare",
                               "IncomeLossFromContinuingOperationsPerBasicAndDilutedShare"]}   # 단위 통화/shares
ALL_PER_SHARE = [t for tags in PER_SHARE_TAGS.values() for t in tags]
# 기간 가중평균 희석 주식수 — EPS 태그가 없는 회사(BAM)의 EPS = 순이익 / 주식수. 더하는 값이 아니라 3개월 값만 쓴다
SHARE_DURATION_TAGS = {"wsh_dil": ["WeightedAverageNumberOfDilutedSharesOutstanding",
                                   "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
                                   "WeightedAverageNumberOfSharesOutstandingBasic",          # BDC(GAIN)
                                   "WeightedAverageLimitedPartnershipUnitsOutstanding",       # MLP(WLKP·GLP)
                                   "AdjustedWeightedAverageShares", "WeightedAverageShares"]}  # IFRS
ALL_SHARE_DURATION = [t for tags in SHARE_DURATION_TAGS.values() for t in tags]
SHARE_TAGS = [("dei", "EntityCommonStockSharesOutstanding", "shares_dei"),
              ("us-gaap", "CommonStockSharesOutstanding", "shares_gaap"),
              ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", "shares_wavg")]
COLS = ["cik", "tag", "start", "end", "val", "filed", "form", "cur"]   # cur: 보고 통화 (외국 기업은 EUR·JPY 등 → update 에서 달러 환산)
NAMESPACES = ("us-gaap", "ifrs-full")


def _units(body: dict, kind: str):
    """kind="money": 통화 단위(USD·EUR…), "per_share": 통화/주, "shares": 주식 수. → (통화 또는 None, 값 목록)"""
    for u, xs in body.get("units", {}).items():
        if kind == "money" and len(u) == 3 and u.isalpha() and u.isupper():
            yield u, xs
        elif kind == "per_share" and len(u) == 10 and u.endswith("/shares") and u[:3].isupper():
            yield u[:3], xs
        elif kind == "shares" and u in ("shares", "units"):
            yield None, xs


def load_env(path: Path = Path(__file__).parent / ".env") -> None:
    """저장소의 .env (KEY=VALUE 줄) 를 환경변수로 읽는다. 이미 설정된 환경변수가 우선. 파일이 없으면 아무것도 안 한다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k and not k.startswith("#"):
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def check_user_agent(ua: str) -> str:
    ua = (ua or "").strip()
    if "@" not in ua:
        raise SystemExit('SEC_USER_AGENT 가 없습니다. 저장소 루트의 .env 에 SEC_USER_AGENT="이름 이메일" 을 넣거나 환경변수로 설정한 뒤 '
                         "python Desktop/sync_env.py --apply")
    return ua


def load_tickers(js: dict) -> pd.DataFrame:
    df = pd.DataFrame(js["data"], columns=js["fields"])
    df = df[df.exchange.isin(EXCHANGES)]
    return df.drop_duplicates("cik").reset_index(drop=True)   # 다중 클래스는 SEC 목록 첫 티커


def extract_facts(obj: dict) -> list[tuple]:
    cik, f, rows = int(obj["cik"]), obj.get("facts", {}), []
    for ns in NAMESPACES:   # 미국 기준 + IFRS(외국 기업). 같은 기간 중복은 fundamentals 가 최신 접수값으로 정리한다
        g = f.get(ns, {})
        for tags, kind, duration in ((ALL_USD, "money", True), (ALL_INSTANT, "money", False),
                                     (ALL_PER_SHARE, "per_share", True), (ALL_SHARE_DURATION, "shares", True)):
            for tag in tags:
                if tag not in g:
                    continue
                for cur, xs in _units(g[tag], kind):
                    for x in xs:
                        if ("start" in x) == duration and x["end"] >= MIN_END:   # 손익·현금흐름은 기간 값, 재무상태표는 시점 값
                            rows.append((cik, tag, x.get("start"), x["end"], x["val"], x["filed"], x.get("form", ""), cur))
    gaap = f.get("us-gaap", {})
    # 코인 평가·처분손익: CryptoAsset…Gain/Loss… 변형이 회사마다 12종 넘게 갈린다 → 영업손익에 들어가는 것만 크기(절댓값)로 모은다
    for tag, body in gaap.items():
        if tag.startswith("CryptoAsset") and ("Gain" in tag or "Loss" in tag) and not (
                tag.endswith("Nonoperating") and not tag.endswith("OperatingAndNonoperating")):
            for x in body.get("units", {}).get("USD", []):
                if "start" in x and x["end"] >= MIN_END:
                    rows.append((cik, "crypto_gl", x["start"], x["end"], abs(x["val"]), x["filed"], x.get("form", ""), "USD"))
    for ns, tag, name in SHARE_TAGS:
        for x in f.get(ns, {}).get(tag, {}).get("units", {}).get("shares", []):
            if x["end"] >= MIN_END:
                rows.append((cik, name, None, x["end"], x["val"], x["filed"], x.get("form", ""), None))
    return rows


def build_facts(zip_path, ciks: set[int]) -> pd.DataFrame:
    parts, rows, bad = [], [], 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            try:
                cik = int(name[3:13])
            except ValueError:
                continue
            if cik not in ciks:
                continue
            try:
                rows += extract_facts(json.loads(z.read(name)))
            except (json.JSONDecodeError, KeyError, TypeError):
                bad += 1
            if len(rows) > 1_000_000:   # 메모리: 튜플 목록을 100만 행마다 압축된 표로 (1,400만 행 튜플은 수 GB)
                parts.append(_frame(rows))
                rows = []
    if bad:
        print(f"  companyfacts 파싱 실패 {bad}개 건너뜀")
    parts.append(_frame(rows))
    df = pd.concat(parts, ignore_index=True)
    for c in ("tag", "form", "cur"):
        df[c] = df[c].astype("category")
    return df


def _frame(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLS)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
        df[c] = df[c].where(df[c] >= "1990-01-01")   # SEC 원본 오타 날짜(예: 0202-02-01) → NaT (pandas 3 은 그대로 파싱한다)
    # 주식수(shares_*)는 start 가 원래 없다. 기간 태그에서 start 가 NaT 면 오타 날짜다. 접수일보다 뒤에 끝나는 기간(예: 2034년)도 오타
    bad_dates = df.end.isna() | df.filed.isna() | (df.tag.isin(ALL_USD + ALL_PER_SHARE + ALL_SHARE_DURATION) & df.start.isna()) | (df.end > df.filed)
    df = df[~bad_dates].reset_index(drop=True)
    for c in ("tag", "form", "cur"):
        df[c] = df[c].astype("category")
    return df


LINKS = Path(__file__).parent / "cik_links.csv"   # 지주회사 재편 등으로 SEC 법인 번호가 바뀐 회사: 옛 번호 이력을 새 번호로 잇는다


def load_links() -> pd.DataFrame:
    return pd.read_csv(LINKS) if LINKS.exists() else pd.DataFrame(columns=["new_cik", "old_cik"])


def link_predecessors(df: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """옛 법인 번호를 새 번호로 바꾼다. 옛 법인 행은 새 법인 첫 공시 이전 접수분만 — 재편 뒤에도 공시하는 자회사
    (BlackRock Finance 등) 값이 섞이지 않게. 같은 기간이 겹치면 이후 단계(dedupe)가 나중에 접수된 새 법인 값을 쓴다."""
    if links.empty:
        return df
    df = df.copy()
    if "filed" in df:
        start = df.groupby("cik").filed.min()
        for new, old in zip(links.new_cik.astype(int), links.old_cik.astype(int)):
            if new in start.index:
                df = df[~((df.cik == old) & (df.filed >= start[new]))]
    df["cik"] = df.cik.replace(dict(zip(links.old_cik.astype(int), links.new_cik.astype(int))))
    return df


def build_companies(zip_path, tickers: pd.DataFrame) -> pd.DataFrame:
    want = {f"CIK{c:010d}.json": c for c in tickers.cik}
    sic, desc = {}, {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name not in want:
                continue
            try:
                j = json.loads(z.read(name))
            except json.JSONDecodeError:
                continue
            s = str(j.get("sic") or "")
            sic[want[name]] = int(s) if s.isdigit() else None
            desc[want[name]] = j.get("sicDescription") or ""
    out = tickers.copy()
    out["sic"] = out.cik.map(sic).astype("Int64")
    out["sic_desc"] = out.cik.map(desc).fillna("")
    return out


def download(url: str, dest: Path, ua: str) -> str:
    """"downloaded" | "not_modified"(Last-Modified 같음) | "cache_fallback"(실패 → 기존 파일 사용)."""
    stamp = dest.with_name(dest.name + ".lastmod")
    h = {"User-Agent": ua}
    if dest.exists() and stamp.exists():
        h["If-Modified-Since"] = stamp.read_text()
    try:
        with requests.get(url, headers=h, stream=True, timeout=60) as r:
            if r.status_code == 304:
                print(f"  {dest.name}: 변경 없음")
                return "not_modified"
            if r.status_code == 403:
                raise SystemExit("SEC 403 — SEC_USER_AGENT(이름 이메일) 확인")
            r.raise_for_status()
            tmp = dest.with_name(dest.name + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            if lm := r.headers.get("Last-Modified"):
                stamp.write_text(lm)
            print(f"  {dest.name}: 다운로드 {dest.stat().st_size / 1e9:.2f}GB")
            return "downloaded"
    except requests.RequestException as e:
        if dest.exists():
            print(f"  ⚠️ {dest.name} 다운로드 실패({e}) → 기존 파일 사용")
            return "cache_fallback"
        raise


def main():
    load_env()
    ua = check_user_agent(os.environ.get("SEC_USER_AGENT", ""))
    DATA.mkdir(exist_ok=True)
    tj = DATA / "tickers.json"
    st = {"tickers": "fresh"}
    try:
        r = requests.get(TICKERS_URL, headers={"User-Agent": ua}, timeout=30)
        if r.status_code == 403:
            raise SystemExit("SEC 403 — SEC_USER_AGENT(이름 이메일) 확인")
        r.raise_for_status()
        js = r.json()
        tj.write_text(json.dumps(js), encoding="utf-8")
    except requests.RequestException as e:
        if not tj.exists():
            raise
        print(f"  ⚠️ 티커 목록 실패({e}) → 캐시 사용")
        st["tickers"] = "cache_fallback"
        js = json.loads(tj.read_text(encoding="utf-8"))
    tickers = load_tickers(js)
    print(f"  상장 티커(CIK 기준) {len(tickers)}개")
    st["companyfacts"] = download(FACTS_URL, DATA / "companyfacts.zip", ua)
    links = load_links()
    # 태그나 법인 연결표를 바꾸면 zip 이 그대로여도 다시 만든다
    stamp, want = DATA / "facts.tags", json.dumps(ALL_USD + ALL_INSTANT + ALL_PER_SHARE + ALL_SHARE_DURATION + ["crypto_gl", "ifrs+cur"]
                                                  + [f"{a}<{b}" for a, b in zip(links.new_cik, links.old_cik)])
    if (st["companyfacts"] == "downloaded" or not (DATA / "facts.parquet").exists()
            or not stamp.exists() or stamp.read_text() != want):
        ciks = set(tickers.cik) | set(links.old_cik.astype(int))
        link_predecessors(build_facts(DATA / "companyfacts.zip", ciks), links).to_parquet(DATA / "facts.parquet")
        stamp.write_text(want)
    st["submissions"] = download(SUBS_URL, DATA / "submissions.zip", ua)
    if st["submissions"] == "downloaded" or not (DATA / "companies.parquet").exists():
        build_companies(DATA / "submissions.zip", tickers).to_parquet(DATA / "companies.parquet")
    return st


if __name__ == "__main__":
    main()
