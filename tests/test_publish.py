from publish import mcap_band, sanitize


def _site():
    return {"meta": {"generated_at": "x"},
            "strategies": {"buffett": {"kind": "score"}},
            "stocks": {"A": {"name": "A", "sic": 3570, "sic_desc": "", "close": 66.3, "chg_1d": 0.01, "mcap": 2.4e9,
                             "m": {"roic_med10": 0.3, "close": 66.3}, "passes": ["buffett"],
                             "checks": {"oneil": [{"name": "주가 ≥ $10", "metric": "close", "value": 66.3, "pass": True},
                                                  {"name": "RS ≥ 70", "metric": "rs", "value": 96, "pass": True}]},
                             "turn": {"turn1": {"market_cap": 2.4e9, "ps": 3.1,
                                                "checks": [{"name": "시가총액 $0.5~20B", "value": 2.4e9, "pass": True}]}}}}}


def test_sanitize_drops_raw_yahoo_quotes_and_bands_market_cap():
    out = sanitize(_site())
    a = out["stocks"]["A"]
    assert "close" not in a and "chg_1d" not in a and "mcap" not in a and a["mcap_band"] == "$1B–10B"
    assert "close" not in a["m"] and a["m"]["roic_med10"] == 0.3
    chk = {c["name"]: c for c in a["checks"]["oneil"]}
    assert chk["주가 ≥ $10"]["value"] is None and chk["주가 ≥ $10"]["pass"] is True and chk["RS ≥ 70"]["value"] == 96
    t = a["turn"]["turn1"]
    assert "market_cap" not in t and t["ps"] == 3.1 and t["checks"][0]["value"] is None
    assert out["meta"]["public"] is True and "투자 권유" in out["meta"]["disclaimer"]


def test_mcap_band_edges():
    assert [mcap_band(v) for v in (2e8, 3e8, 9.9e9, 1e10, 2e11, None)] == \
        ["$300M 미만", "$300M–1B", "$1B–10B", "$10B–100B", "$100B+", None]


def test_text_fields_refreshed_from_code():   # 계산 결과 파일의 설명 문구는 현재 코드 정의로 덮어쓴다
    from publish import refresh_text
    from strategies import by_id
    site = {"meta": {"definitions": [{"name": "옛 정의", "def": "옛 문구"}]},
            "strategies": {"buffett": {"kind": "score", "name": "x", "desc": "옛 설명", "source": "옛 출처", "diffs": ["옛 문구"]}},
            "stocks": {}}
    out = refresh_text(site)
    assert out["strategies"]["buffett"]["diffs"] == by_id("buffett").diffs
    assert out["meta"]["definitions"][0]["name"] != "옛 정의"


def test_blocklisted_words_block_publish(tmp_path):
    import pytest
    from publish import guard
    bl = tmp_path / "blocklist"
    bl.write_text("secretapp\n", encoding="utf-8")
    guard('{"ok": "fine"}', bl)
    with pytest.raises(SystemExit):
        guard('{"x": "SecretApp 조건"}', bl)
