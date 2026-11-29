"""스크리닝 조건 — 영상(체슬리TV 26.10.10) 슬라이드 50·55 기반 + 실무 조사 반영. 임계값은 CONFIG 한 곳.
영상에 수치가 없어 넣지 않은 것: Part 1 점수(흑전 강도 40·성장성 35·지속성 25),
Part 2 '레버리지 약한 기업'·'주식보상 과다 기업' 제외.
조건은 _conds 한 곳에만 쓴다 — 깔때기(part1/part2)와 종목 상세(checks)가 같은 목록을 쓰므로 어긋날 수 없다."""
import pandas as pd

CONFIG = {
    "mcap_min": 500e6, "mcap_max": 20e9,   # 상한은 Part 1 만. Part 2 는 '시총 $500M 이상'
    "min_dollar_volume_20d": 1e6,          # 가정: Part 1 은 영상에 수치 없음
    "p2_min_dollar_volume_20d": 5e6,
    "exclude_sic": [2833, 2834, 2835, 2836, 8731],   # 제약·바이오
    "p2_exclude_sic_range": [6000, 6799],            # 금융(은행·보험·증권)·리츠(6798)·스팩(6770). OTC 는 수집 단계에서 제외
    "stale_days": 135,
    "p1_profit_min": 20e6,                 # 최근 분기 영업이익 OR EBITDA (그 지표가 흑전)
    "p1_turn_types": ["YoY", "TTM"],       # 영상은 QoQ 도 인정 — 항공사 같은 계절성 흑전이 섞여 뺐다. 영상 재현은 ["QoQ", "YoY", "TTM"]
    "p1_crypto_gl_max_ratio": 0.5,         # 가정: 코인 평가손익이 영업이익의 절반 이상이면 제외 (사업이 아니라 코인 가격)
    "p1_rev_cagr_min": 0.10,
    # Part 1 등급 '확인' = 진짜 턴어라운드 (일회성 비용 제외 영업이익 기준). 미달이면 '관찰'로 남기고 이유를 붙인다
    "p1_confirm_loss_q": 4,   # 가정: 직전 8분기 중 적자 횟수 — 원래 흑자 기업의 일시적 부진과 구분
    "p1_confirm_run_q": 2,    # 가정: 연속 흑자 분기 — 장기 적자 뒤 첫 흑자는 약 절반이 다음 분기 다시 적자(조사 보고서, 1990~2002 소형주)
    "p2_rev_yoy_min": 0.20,                # 최근 분기 매출 전년 동기 대비
    "p2_adj_op_margin_max": 0.15,          # 조정 영업이익률(영업이익+SBC)
    "p2_breakeven_max_q": 8,               # 슬라이드 '추정 흑자전환 8분기 이내'. 영업이익률 개선 속도 기준(breakeven_margin_q)
                                           # — 금액 기준(breakeven_q)이면 영상 22선 중 SNOW·TTAN 등 9개가 10분기를 넘는다
    "acq_share_max": 0.25,   # 가정: 최근 3년 인수 지출이 연매출의 25% 이상이면 '인수 성장' (QXO 87%·CMCO 149%·CSGP 64%, 나머지 대부분 3% 이하)
    "cyclical_sic_ranges": [[1000, 1499], [2900, 2999], [3300, 3399]],   # 광업·석유가스, 정유, 1차 금속 — 흑자가 시황일 수 있다
    "p2_confirm_sbc_max": 0.20,   # 가정: Part 2 등급 '확인'의 SBC/매출 상한. 영상·조사의 '10% 넘으면 주의'를 쓰면 확인이 거의 없어 소프트웨어 통상 수준으로 완화
    "cagr_years": 3,
    "cagr_fallback": True,   # 이력 3년 미만이면 2년→1년 CAGR
    "sbc_warn_ratio": 0.10,
}


def _turned(s, types):
    """흑전 유형 문자열('QoQ/YoY') 에 허용 유형이 하나라도 있는가. 허용 목록이 비면 전부 False."""
    return s.fillna("").str.split("/").map(lambda x: bool(set(x) & set(types)))


def _conds(df, part, cfg):
    """[(깔때기 단계, 조건 이름, 값, 조건 설명, 통과 마스크)]. 마스크가 전부 True 인 행은 '참고' 표시용."""
    info = pd.Series(True, index=df.index)
    bio = df.sic.isin(cfg["exclude_sic"])
    fresh = ("최신 공시", "최근 분기말", df.last_end, f"{cfg['stale_days']}일 이내", ~df.stale.astype(bool))
    if part == 1:
        p, types = cfg["p1_profit_min"], cfg["p1_turn_types"]
        turn, grow, size, excl = ("흑전 신호 (영업이익 또는 EBITDA ≥ $20M)",
                                  f"성장성 (매출 CAGR ≥ {cfg['p1_rev_cagr_min']:.0%} · TTM 역성장 제외)",
                                  "시총 · 유동성", "제약·바이오 · 코인 평가손익 제외")
        return [
            fresh,
            (turn, "흑전 유형", "영업이익 " + df.turn_op.replace("", "-") + " / EBITDA " + df.turn_ebitda.replace("", "-"),
             f"≥ ${p / 1e6:.0f}M 인 지표가 {'·'.join(types) or '(없음)'} 흑전 (일회성 비용 제외 기준)",
             ((df.op_income_q >= p) & _turned(df.turn_op, types)) | ((df.ebitda_q >= p) & _turned(df.turn_ebitda, types))),
            (turn, "직전 8분기 중 적자 횟수", df.loss_q_8, "참고", info),
            (turn, "최근 분기 영업이익", df.op_income_q, "참고", info),
            (turn, "최근 분기 EBITDA", df.ebitda_q, "참고", info),
            (grow, "매출 CAGR", df.rev_cagr, f"≥ {cfg['p1_rev_cagr_min']:.0%} (이력이 짧으면 2·1년)",
             df.rev_cagr >= cfg["p1_rev_cagr_min"]),
            (grow, "TTM 매출 YoY", df.rev_yoy_ttm, "> 0%", df.rev_yoy_ttm > 0),
            (size, "시가총액", df.market_cap, f"${cfg['mcap_min'] / 1e9:.1f}B ~ ${cfg['mcap_max'] / 1e9:.0f}B",
             df.market_cap.between(cfg["mcap_min"], cfg["mcap_max"])),
            (size, "20일 평균 거래대금", df.dollar_volume_20d, f"≥ ${cfg['min_dollar_volume_20d'] / 1e6:.0f}M",
             df.dollar_volume_20d >= cfg["min_dollar_volume_20d"]),
            (excl, "SIC (제약·바이오)", df.sic, "제약·바이오 아님", ~bio),
            (excl, "코인 평가손익", df.crypto_gl_q, f"영업이익의 {cfg['p1_crypto_gl_max_ratio']:.0%} 미만",
             ~((df.crypto_gl_q > 0) & (df.crypto_gl_q >= cfg["p1_crypto_gl_max_ratio"] * df.op_income_q.abs())).fillna(False)),
        ]
    lo, hi = cfg["p2_exclude_sic_range"]
    size, fund, prof = (f"시총 · 거래대금 · 매출 YoY ≥ {cfg['p2_rev_yoy_min']:.0%}",
                        "펀더멘탈 (GAAP 적자 축소 · 조정 EBITDA 흑자)", f"수익성 개선 (추정 흑전 ≤ {cfg['p2_breakeven_max_q']}분기)")
    return [
        fresh,
        ("금융·리츠·스팩 제외", "SIC (금융·리츠·스팩)", df.sic, "금융·리츠·스팩 아님", ~df.sic.between(lo, hi).fillna(False)),
        (size, "시가총액", df.market_cap, f"≥ ${cfg['mcap_min'] / 1e9:.1f}B (상한 없음)", df.market_cap >= cfg["mcap_min"]),
        (size, "20일 평균 거래대금", df.dollar_volume_20d, f"≥ ${cfg['p2_min_dollar_volume_20d'] / 1e6:.0f}M",
         df.dollar_volume_20d >= cfg["p2_min_dollar_volume_20d"]),
        (size, "분기 매출 YoY", df.rev_yoy_q, f"≥ {cfg['p2_rev_yoy_min']:.0%}", df.rev_yoy_q >= cfg["p2_rev_yoy_min"]),
        (fund, "최근 분기 영업이익", df.op_income_q, "< 0 (GAAP)", df.op_income_q < 0),
        (fund, "최근 4분기 영업이익", df.op_ttm, "< 0 (상장 직후 결측은 통과)", ~(df.op_ttm >= 0)),
        (fund, "전년 동기 영업이익 (일회성 제외)", df.op_ex_y1, "올해 분기가 더 큼", df.op_ex_q > df.op_ex_y1),
        (fund, "영업이익률 (일회성 제외, 전년 동기)", df.op_margin_y1, "올해 분기가 더 높음", df.op_margin_q > df.op_margin_y1),
        (fund, "최근 4분기 순이익", df.ni_ttm, "흑자 아님 · 2분기 연속 흑자 아님",
         ~((df.ni_ttm > 0) | df.ni_2q_pos.astype(bool))),
        (fund, "조정 영업이익률", df.adj_op_margin_q, f"≤ {cfg['p2_adj_op_margin_max']:.0%}",
         df.adj_op_margin_q <= cfg["p2_adj_op_margin_max"]),
        (fund, "최근 분기 조정 EBITDA", df.adj_ebitda_q, "> 0", df.adj_ebitda_q > 0),
        (fund, "SIC (제약·바이오)", df.sic, "제약·바이오 아님", ~bio),
        (prof, "조정 영업이익률 (전년 동기)", df.adj_op_margin_y1, "올해 분기가 더 높음", df.adj_op_margin_q > df.adj_op_margin_y1),
        (prof, "추정 흑전까지(분기, 이익률 기준)", df.breakeven_margin_q, f"≤ {cfg['p2_breakeven_max_q']}",
         df.breakeven_margin_q <= cfg["p2_breakeven_max_q"]),
        (prof, "추정 흑전까지(분기, 금액 기준)", df.breakeven_q, "참고", info),
    ]


def _run(df, part, cfg):
    steps = {}
    for step, _, _, _, m in _conds(df, part, cfg):
        steps[step] = steps.get(step, True) & m.fillna(False).astype(bool)
    mask, funnel = pd.Series(True, index=df.index), [("전체", len(df))]
    for name, m in steps.items():
        mask &= m
        funnel.append((name, int(mask.sum())))
    return df[mask], funnel


def part1(df, cfg=CONFIG):
    return _run(df, 1, cfg)


def part2(df, cfg=CONFIG):
    return _run(df, 2, cfg)


def grade(df, part=1, cfg=CONFIG):
    """통과 종목의 등급: '확인' 또는 '관찰 (이유 · 이유)'. 필터가 아니라 표시용 — 다음 분기 확인으로 올라오는지 지켜본다."""
    if part == 1:
        why = {"적자 이력 짧음": df.loss_q_8 < cfg["p1_confirm_loss_q"],
               "흑자 1분기뿐": df.profit_run < cfg["p1_confirm_run_q"]}
    else:
        why = {"주식보상 과다": df.sbc_ratio > cfg["p2_confirm_sbc_max"]}   # 조정 EBITDA·현금흐름 흑자가 SBC 가산 덕일 수 있다
    cyc = pd.concat([df.sic.astype("Float64").between(lo, hi) for lo, hi in cfg["cyclical_sic_ranges"]], axis=1).any(axis=1)
    why = pd.DataFrame({**why, "현금흐름 적자": ~(df.ocf_ttm > 0),
                        "인수 성장": df.acq_3y >= cfg["acq_share_max"] * df.rev_ttm,
                        "원자재 경기민감": cyc.fillna(False).astype(bool)})
    return why.apply(lambda r: f"관찰 ({' · '.join(r.index[r])})" if r.any() else "확인", axis=1)


def checks(r, part, cfg=CONFIG):
    """종목 하나의 조건별 통과 여부 (report.html 상세, 탈락 사유 출력용)."""
    one = pd.DataFrame([r]).infer_objects()
    return [{"name": n, "value": v.iloc[0], "condition": c, "pass": bool(m.fillna(False).iloc[0])}
            for _, n, v, c, m in _conds(one, part, cfg)]
