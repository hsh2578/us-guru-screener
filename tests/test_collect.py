import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

import requests

import collect
from collect import build_companies, build_facts, check_user_agent, download, extract_facts, load_tickers

FAKE = {"cik": 42, "entityName": "X", "facts": {
    "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2026-07-25", "val": 1000, "filed": "2026-08-01", "form": "10-Q"}]}}},
    "us-gaap": {
        "Revenues": {"units": {"USD": [
            {"start": "2026-04-01", "end": "2026-06-30", "val": 50, "filed": "2026-08-01", "form": "10-Q"},
            {"start": "2010-01-01", "end": "2010-03-31", "val": 9, "filed": "2010-05-01", "form": "10-Q"}]}},
        "Assets": {"units": {"USD": [{"end": "2026-06-30", "val": 1, "filed": "2026-08-01", "form": "10-Q"}]}},
        "OperatingIncomeLoss": {"units": {"USD": [
            {"end": "2026-06-30", "val": 7, "filed": "2026-08-01", "form": "10-Q"}]}}}}}


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, body in files.items():
            z.writestr(name, body if isinstance(body, str) else json.dumps(body))
    return path


def test_user_agent_requires_email():
    with pytest.raises(SystemExit):
        check_user_agent("")
    with pytest.raises(SystemExit):
        check_user_agent("research contact")
    assert check_user_agent(" name a@b.com ") == "name a@b.com"


def test_load_tickers_dedupes_cik_and_drops_otc():
    js = {"fields": ["cik", "name", "ticker", "exchange"],
          "data": [[1652044, "Alphabet", "GOOGL", "Nasdaq"], [1652044, "Alphabet", "GOOG", "Nasdaq"],
                   [999, "Pink Co", "PINK", "OTC"], [1067983, "Berkshire", "BRK-B", "NYSE"]]}
    assert load_tickers(js).ticker.tolist() == ["GOOGL", "BRK-B"]


def test_extract_facts_keeps_needed_duration_and_shares():
    rows = extract_facts(FAKE)
    assert {r[1] for r in rows} == {"Revenues", "shares_dei", "Assets"}   # Assets 는 이제 재무상태표 시점 값으로 받는다
    assert (42, "Revenues", "2026-04-01", "2026-06-30", 50, "2026-08-01", "10-Q", "USD") in rows
    assert len(rows) == 3   # 2010 데이터, start 없는 손익 값(OperatingIncomeLoss)은 버린다


def test_build_facts_filters_ciks_and_skips_broken(tmp_path):
    p = _zip(tmp_path / "f.zip", {"CIK0000000042.json": FAKE,
                                  "CIK0000000043.json": {**FAKE, "cik": 43},
                                  "CIK0000000044.json": "{broken"})
    df = build_facts(p, {42, 44})
    assert set(df.cik) == {42}
    assert pd.api.types.is_datetime64_any_dtype(df.end)
    assert df.loc[df.tag == "shares_dei", "start"].isna().all()


def test_build_companies_maps_sic(tmp_path):
    p = _zip(tmp_path / "s.zip", {"CIK0000000042.json": {"sic": "7372", "sicDescription": "Prepackaged Software"},
                                  "CIK0000000042-submissions-001.json": {"sic": "1"},
                                  "CIK0000000043.json": {"sic": ""}})
    t = pd.DataFrame({"cik": [42, 43], "name": ["A", "B"], "ticker": ["A", "B"], "exchange": ["NYSE", "NYSE"]})
    c = build_companies(p, t)
    assert c.sic.iloc[0] == 7372 and c.sic_desc.iloc[0] == "Prepackaged Software"
    assert pd.isna(c.sic.iloc[1])


class FakeResp:
    def __init__(self, status=200, headers=None, body=b"", js=None):
        self.status_code, self.headers, self._body, self._js = status, headers or {}, body, js

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, n):
        yield self._body[:3]
        yield self._body[3:]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self._js


def test_download_304_keeps_existing_file(tmp_path, monkeypatch):
    dest = tmp_path / "f.zip"
    dest.write_bytes(b"old")
    dest.with_name("f.zip.lastmod").write_text("Mon, 01 Jan 2026 00:00:00 GMT")
    monkeypatch.setattr(collect.requests, "get", lambda *a, **k: FakeResp(status=304))
    assert download("http://x", dest, "ua a@b.com") == "not_modified"
    assert dest.read_bytes() == b"old"


def test_download_403_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(collect.requests, "get", lambda *a, **k: FakeResp(status=403))
    with pytest.raises(SystemExit):
        download("http://x", tmp_path / "f.zip", "ua a@b.com")


def test_download_network_error_keeps_existing_or_raises(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(collect.requests, "get", boom)
    dest = tmp_path / "f.zip"
    with pytest.raises(requests.ConnectionError):
        download("http://x", dest, "ua a@b.com")
    dest.write_bytes(b"old")
    assert download("http://x", dest, "ua a@b.com") == "cache_fallback"
    assert dest.read_bytes() == b"old"


def test_download_200_writes_file_and_stamp(tmp_path, monkeypatch):
    lm = "Tue, 13 Oct 2026 00:00:00 GMT"
    monkeypatch.setattr(collect.requests, "get",
                        lambda *a, **k: FakeResp(headers={"Last-Modified": lm}, body=b"abcdef"))
    dest = tmp_path / "f.zip"
    assert download("http://x", dest, "ua a@b.com") == "downloaded"
    assert dest.read_bytes() == b"abcdef"
    assert dest.with_name("f.zip.lastmod").read_text() == lm
    assert not dest.with_name("f.zip.part").exists()


def test_main_ticker_403_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "DATA", tmp_path)
    monkeypatch.setenv("SEC_USER_AGENT", "name a@b.com")
    monkeypatch.setattr(collect.requests, "get", lambda *a, **k: FakeResp(status=403))
    with pytest.raises(SystemExit):
        collect.main()


def test_build_facts_drops_bad_dates(tmp_path):
    rev = [{"start": "2026-04-01", "end": "2026-06-30", "val": 50, "filed": "2026-08-01", "form": "10-Q"},
           {"start": "0202-02-01", "end": "2026-06-30", "val": 8, "filed": "2026-08-01", "form": "10-Q"},
           {"start": "2026-01-01", "end": "0202-03-31", "val": 9, "filed": "2026-08-01", "form": "10-Q"},
           {"start": "2034-04-01", "end": "2034-06-30", "val": 7, "filed": "2026-08-01", "form": "10-Q"}]   # 접수일보다 미래
    obj = {**FAKE, "facts": {**FAKE["facts"], "us-gaap": {"Revenues": {"units": {"USD": rev}}}}}
    p = _zip(tmp_path / "b.zip", {"CIK0000000042.json": obj})
    df = build_facts(p, {42})
    assert sorted(df.val.tolist()) == [50, 1000]
    assert set(df.tag) == {"Revenues", "shares_dei"}
    assert df.end.notna().all() and df.filed.notna().all()


def test_main_reports_source_status(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "LINKS", tmp_path / "no_links.csv")   # 실제 법인 연결표와 격리
    monkeypatch.setattr(collect, "DATA", tmp_path)
    monkeypatch.setenv("SEC_USER_AGENT", "name a@b.com")
    for n in ("companyfacts.zip", "submissions.zip", "tickers.json", "facts.parquet", "companies.parquet"):
        (tmp_path / n).write_text('{"fields": ["cik", "name", "ticker", "exchange"], "data": []}')
    for n in ("companyfacts.zip", "submissions.zip"):
        (tmp_path / (n + ".lastmod")).write_text("x")
    (tmp_path / "facts.tags").write_text(json.dumps(collect.ALL_USD + collect.ALL_INSTANT + collect.ALL_PER_SHARE + collect.ALL_SHARE_DURATION + ["crypto_gl", "ifrs+cur"]))   # 캐시가 현재 태그 목록으로 만들어짐
    js = {"fields": ["cik", "name", "ticker", "exchange"], "data": [[1, "A", "A", "NYSE"]]}
    monkeypatch.setattr(collect.requests, "get",
                        lambda url, **k: FakeResp(js=js) if url == collect.TICKERS_URL else FakeResp(status=304))
    assert collect.main() == {"companyfacts": "not_modified", "submissions": "not_modified", "tickers": "fresh"}

    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(collect.requests, "get", boom)
    assert collect.main() == {"companyfacts": "cache_fallback", "submissions": "cache_fallback",
                              "tickers": "cache_fallback"}


def test_extract_facts_collects_operating_crypto_gains_as_magnitude():   # 태그 변형이 회사마다 달라 접두어로 모은다
    f = lambda v: {"units": {"USD": [{"start": "2026-07-01", "end": "2026-09-30", "val": v, "filed": "2026-11-01", "form": "10-Q"}]}}
    obj = {"cik": 7, "facts": {"us-gaap": {
        "CryptoAssetUnrealizedGainLossOperating": f(-500), "CryptoAssetRealizedAndUnrealizedGainLossOperatingAndNonoperating": f(300),
        "CryptoAssetUnrealizedLossOperating": f(200), "CryptoAssetRealizedAndUnrealizedGainLossNonoperating": f(9999),
        "CryptoAssetFairValue": {"units": {"USD": [{"end": "2026-09-30", "val": 1, "filed": "2026-11-01", "form": "10-Q"}]}}}}}
    rows = [r for r in extract_facts(obj) if r[1] == "crypto_gl"]
    assert sorted(r[4] for r in rows) == [200, 300, 500]      # 영업외 전용(Nonoperating)과 잔액(FairValue)은 제외


def test_main_rebuilds_facts_when_tag_list_changes(tmp_path, monkeypatch):   # 태그를 추가해도 zip 이 안 바뀌면 옛 parquet 을 쓰던 문제
    monkeypatch.setattr(collect, "LINKS", tmp_path / "no_links.csv")   # 실제 법인 연결표와 격리
    monkeypatch.setattr(collect, "DATA", tmp_path)
    monkeypatch.setenv("SEC_USER_AGENT", "name a@b.com")
    js = {"fields": ["cik", "name", "ticker", "exchange"], "data": [[42, "X", "X", "Nasdaq"]]}
    monkeypatch.setattr(collect.requests, "get", lambda *a, **k: FakeResp(body=json.dumps(js).encode(), js=js))
    monkeypatch.setattr(collect, "download", lambda url, dest, ua: "not_modified")
    built = []
    monkeypatch.setattr(collect, "build_facts", lambda p, c: built.append(1) or pd.DataFrame({"cik": [42], "tag": ["Revenues"]}))
    monkeypatch.setattr(collect, "build_companies", lambda p, t: pd.DataFrame({"cik": [42]}))
    collect.main()
    collect.main()
    assert len(built) == 1                                          # 같은 태그 목록이면 다시 만들지 않는다
    monkeypatch.setattr(collect, "ALL_USD", collect.ALL_USD + ["NewTag"])
    collect.main()
    assert len(built) == 2


def test_extract_facts_keeps_balance_sheet_instants_and_per_share():
    obj = {"cik": 9, "facts": {"us-gaap": {
        "AssetsCurrent": {"units": {"USD": [{"end": "2026-06-30", "val": 70, "filed": "2026-08-01", "form": "10-Q"}]}},
        "EarningsPerShareDiluted": {"units": {"USD/shares": [
            {"start": "2026-04-01", "end": "2026-06-30", "val": 1.25, "filed": "2026-08-01", "form": "10-Q"}]}},
        "Assets": {"units": {"USD": [{"end": "2010-12-31", "val": 1, "filed": "2011-02-01", "form": "10-K"}]}}}}}
    rows = extract_facts(obj)
    assert (9, "AssetsCurrent", None, "2026-06-30", 70, "2026-08-01", "10-Q", "USD") in rows
    assert (9, "EarningsPerShareDiluted", "2026-04-01", "2026-06-30", 1.25, "2026-08-01", "10-Q", "USD") in rows
    assert not any(r[1] == "Assets" for r in rows)            # MIN_END 2011-01-01 이전
    assert collect.MIN_END == "2011-01-01"


def test_capex_tags_cover_capital_improvements_and_other_ppe():
    for t in ("PaymentsForCapitalImprovements", "PaymentsToAcquireOtherPropertyPlantAndEquipment",
              "PaymentsToAcquireOilAndGasPropertyAndEquipment"):
        assert t in collect.USD_TAGS["capex"]


def test_extract_facts_reads_ifrs_in_reporting_currency():   # NVO: IFRS·덴마크 크로네, 연간만
    x = lambda v: {"start": "2025-01-01", "end": "2025-12-31", "val": v, "filed": "2026-02-05", "form": "20-F"}
    obj = {"cik": 5, "facts": {"ifrs-full": {"Revenue": {"units": {"DKK": [x(300)]}},
                                             "BasicEarningsLossPerShare": {"units": {"DKK/shares": [x(23.0)]}}}}}
    rows = collect.extract_facts(obj)
    assert (5, "Revenue", "2025-01-01", "2025-12-31", 300, "2026-02-05", "20-F", "DKK") in rows
    assert (5, "BasicEarningsLossPerShare", "2025-01-01", "2025-12-31", 23.0, "2026-02-05", "20-F", "DKK") in rows


def test_link_predecessors_relabels_old_cik():   # XOM: 새 지주회사 법인 번호로 옛 Exxon Mobil Corp 이력을 잇는다
    from collect import link_predecessors
    df = pd.DataFrame({"cik": [34088, 2115436, 999], "val": [1.0, 2.0, 3.0]})
    links = pd.DataFrame({"new_cik": [2115436], "old_cik": [34088]})
    assert link_predecessors(df, links).cik.tolist() == [2115436, 2115436, 999]


def test_cik_links_file_is_one_to_one():
    links = pd.read_csv(Path(__file__).parent.parent / "cik_links.csv")
    assert links.old_cik.is_unique and links.new_cik.is_unique and not set(links.old_cik) & set(links.new_cik)



def test_link_predecessors_drops_old_filings_after_new_entity_starts():   # BLK: 재편 뒤 자회사(BlackRock Finance) 공시는 섞지 않는다
    from collect import link_predecessors
    df = pd.DataFrame({"cik": [1364742, 1364742, 2012383], "val": [1.0, 2.0, 3.0],
                       "filed": pd.to_datetime(["2023-02-01", "2025-03-01", "2024-11-01"])})
    links = pd.DataFrame({"new_cik": [2012383], "old_cik": [1364742]})
    out = link_predecessors(df, links)
    assert out.val.tolist() == [1.0, 3.0] and set(out.cik) == {2012383}


def test_load_env_reads_dotenv_without_overriding(tmp_path, monkeypatch):
    from collect import load_env
    (tmp_path / ".env").write_text('# 주석\nSEC_USER_AGENT="name me@example.com"\nOTHER=1\n', encoding="utf-8")
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setenv("OTHER", "keep")
    load_env(tmp_path / ".env")
    import os
    assert os.environ["SEC_USER_AGENT"] == "name me@example.com" and os.environ["OTHER"] == "keep"
