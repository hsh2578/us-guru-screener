"""공개용 사이트 스냅샷 만들기: data/site.json → docs/data/site.json (GitHub Pages).

야후 파이낸스 약관은 시세 재배포를 금지하므로 원본 시세(주가·등락률·거래대금·시가총액 실수치)는 빼고,
시가총액은 규모 구간으로만 남긴다. 재무(SEC EDGAR, 미국 정부 공공 자료)와 계산된 비율·순위·점수만 공개한다.

    python update.py      # 로컬에서 계산 (data/site.json)
    python publish.py     # docs/ 에 공개용 스냅샷
"""
import copy
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
RAW = {"close", "chg_1d", "mcap", "dollar_volume_20d", "div_ttm", "dps_fy", "market_cap"}   # 원본 시세 열
RAW_CHECK = ("주가", "거래대금", "시가총액")   # 값이 원본 시세인 조건 (통과 여부만 남긴다)
DISCLAIMER = ("투자 권유가 아닙니다. 개인 연구·포트폴리오 목적의 스크리너이며 수익을 보장하지 않습니다. "
              "모든 가중치·임계값은 대가의 원칙을 옮긴 설계값이고 백테스트로 검증하지 않았습니다. "
              "재무: SEC EDGAR(공공 자료). 가격 기반 지표는 Yahoo Finance 시세로 계산했으며 원본 시세는 싣지 않습니다.")


BLOCKLIST = ROOT / ".publish_blocklist"   # 공개본에 들어가면 안 되는 단어 (한 줄에 하나, git 에 올리지 않는 로컬 파일)


def guard(text: str, blocklist: Path = BLOCKLIST) -> None:
    """공개 파일에 금지어가 있으면 쓰지 않고 멈춘다."""
    words = [w.strip() for w in blocklist.read_text(encoding="utf-8").splitlines() if w.strip()] if blocklist.exists() else []
    hit = [w for w in words if w.lower() in text.lower()]
    if hit:
        raise SystemExit(f"공개 금지어 발견: {hit} — 코드·문구를 고친 뒤 다시 실행")


def refresh_text(site: dict) -> dict:
    """전략 설명·출처·원전과 다른 점·지표 정의를 현재 코드 정의로 덮어쓴다 (계산 결과 파일의 옛 문구 방지)."""
    from metrics import DEFINITIONS
    from quant import QUANT
    from strategies import STRATEGIES
    by = {s.id: s for s in STRATEGIES + QUANT}
    for sid, e in site["strategies"].items():
        if sid in by:
            s = by[sid]
            e.update(name=s.name, desc=s.desc, source=s.source, diffs=list(s.diffs))
    site["meta"]["definitions"] = [{"name": n, "def": d} for n, d in DEFINITIONS]
    return site


def mcap_band(v) -> str | None:
    if v is None:
        return None
    for lo, label in ((1e11, "$100B+"), (1e10, "$10B–100B"), (1e9, "$1B–10B"), (3e8, "$300M–1B")):
        if v >= lo:
            return label
    return "$300M 미만"


def _clean_checks(checks: list) -> list:
    return [{**c, "value": None} if c.get("metric") in RAW or any(k in c.get("name", "") for k in RAW_CHECK) else c
            for c in checks]


def sanitize(site: dict) -> dict:
    s = copy.deepcopy(site)
    s["meta"].update(public=True, disclaimer=DISCLAIMER)
    for st in s["stocks"].values():
        st["mcap_band"] = mcap_band(st.get("mcap"))
        for k in RAW:
            st.pop(k, None)
            st["m"].pop(k, None)
        st["checks"] = {sid: _clean_checks(cs) for sid, cs in st["checks"].items()}
        for rec in st.get("turn", {}).values():
            for k in RAW:
                rec.pop(k, None)
            rec["checks"] = _clean_checks(rec.get("checks", []))
    return s


def main(src: Path = ROOT / "data" / "site.json", out: Path = ROOT / "docs"):
    site = sanitize(refresh_text(json.loads(src.read_text(encoding="utf-8"))))
    body = json.dumps(site, ensure_ascii=False, allow_nan=False)
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    guard(body)
    guard(html)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "site.json").write_text(body, encoding="utf-8")
    shutil.copy(ROOT / "index.html", out / "index.html")
    shutil.copy(ROOT / "sic_ko.json", out / "sic_ko.json")
    print(f"docs/ 갱신: 종목 {len(site['stocks'])}개, 기준 {site['meta'].get('data_as_of')}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data" / "site.json")
    main(ap.parse_args().src)
