"""전략 정의 — 하드 필터(Cond) + 점수 지표(Factor) + 원전 충족 배지(Badge). 결측 = 그 조건 탈락.
가중치·임계값은 모두 설계값 [설계값 · 백테스트 미검증]. 근거: reports/미국 대가 스크리너 점수 재설계.md"""
import operator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


@dataclass
class Cond:
    label: str
    metric: str
    op: str                                    # > >= < <= between true false present(값 있음)
    value: float | tuple | str | None = None   # str 이면 다른 지표 열과 비교, between 은 (lo, hi) 열린 구간


@dataclass
class Factor:
    metric: str
    weight: float
    label: str
    higher_better: bool = True
    sector_neutral: bool = False
    block: str = ""          # 축 이름 (멀티팩터 Q·V·M) — Strategy.block_floor 와 함께 쓴다


@dataclass
class Badge:
    label: str
    conds: list   # list[Cond] — 모두 통과하면 배지


@dataclass
class Strategy:
    id: str
    name: str
    group: str
    desc: str
    conds: list[Cond]
    cols: list[tuple[str, str]]
    source: str = ""
    diffs: list[str] = field(default_factory=list)
    kind: str = "score"             # score = scoring.score, rank = 마법공식(quant.rank), filter = 필터만
    universe: str = "universe"
    factors: list = field(default_factory=list)   # list[scoring.Factor]
    badges: list = field(default_factory=list)    # list[scoring.Badge]
    block_floor: float | None = None   # 모든 축(block)의 유니버스 백분위가 이 값 초과여야 통과
    sector_cap: float | None = 0.3     # 상위 N 안 한 산업(Fama-French 12) 비중 상한, None = 상한 없음(테마 집중 전략)


C = Cond
NOTE = " · 가중치 [설계값 · 백테스트 미검증]"


def _f(metric, weight, label, hb=True, sec=False):
    return Factor(metric, weight, label, hb, sec)


def _b(label, *conds):
    return Badge(label, list(conds))


EX_FIN = C("금융 제외", "is_fin", "false")
EX_UTIL = C("유틸리티 제외", "is_util", "false")
EX_REIT = C("리츠 제외", "is_reit", "false")
SKIPPED = "1차 버전 생략: Beneish M-score (발생액 상위 5%는 '발생액 주의' 배지로만 표시)"

STRATEGIES = [
    Strategy("buffett", "워렌 버핏의 전략", "guru", "10년 내내 높은 자본수익률을 낸 해자 기업을 합리적인 가격에", [
        EX_FIN, C("10년 중 순손실 ≤ 1년", "loss_n10", "<=", 1), C("EBIT ≥ $75M", "ebit", ">=", 75e6),
        C("ROIC 10년 중앙값 ≥ 15%", "roic_med10", ">=", 0.15), C("ROIC < 10% 인 해 ≤ 2년", "roic_low_n10", "<=", 2),
        C("장기부채 ≤ 순이익 × 5", "ltd_ni", "<=", 5), C("FCF > 0", "fcf", ">", 0),
        C("이익수익률 ≥ 4% (장기 국채 수준)", "ep", ">=", 0.04), C("10년 중 EPS 감소 ≤ 2년", "eps_down_n10", "<=", 2)],
        [("roic_med10", "ROIC 10년 중앙값"), ("roe_min10", "ROE 10년 최저"), ("ep", "이익수익률")],
        source="버크셔 해서웨이 주주서한(장기 ROE·낮은 부채·이해 가능한 사업) [V], Validea 'Patient Investor'·『Buffettology』 "
               "자격 기준(ROE 매년 > 10%·평균 ≥ 15%, 총자본수익률 ≥ 12%, 장기부채 ≤ 순이익 5배, FCF > 0) [S]" + NOTE,
        diffs=["Validea 의 ROE 조건(매년 > 10%·평균 ≥ 15%)과 자본 > 0 대신 ROIC(세후 EBIT / 투하자본) 조건을 쓴다. 13F 대조에서 "
               "버핏 보유 MCO·DVA 는 자사주 매입으로 자본이 음수, KO·GOOGL 은 일회성 비용 한 해 때문에 ROE 조건에서 떨어졌다.",
               "은행·보험은 ROIC·FCF·순부채가 의미 없어 제외한다 — 실제 버핏 보유 비중의 약 27%(BAC·AXP·CB 등)가 금융주다.",
               "하드 필터 '세전이익 ≥ $75M' 은 EBIT(영업이익, 없으면 세전이익 + 이자) ≥ $75M 으로.",
               "'E/P − 10년물 국채금리'는 금리가 모든 종목에 같아 순위가 E/P 와 같으므로 E/P 로 쓴다.",
               "버핏의 질적 판단(경영진·해자)은 정량화하지 않는다. ROIC·ROE 의 10년 수준과 안정성으로 대신한다.", SKIPPED],
        factors=[_f("roic_med10", 20, "ROIC 10년 중앙값"), _f("roe_min10", 10, "ROE 10년 최저"), _f("roe_avg10", 5, "ROE 10년 평균"),
                 _f("gp_assets", 10, "GP/A", sec=True), _f("eps_slope10", 10, "EPS 10년 로그 기울기"),
                 _f("roic_sd10", 10, "ROIC 변동성", hb=False), _f("ltd_ni", 15, "장기부채/순이익", hb=False),
                 _f("ep", 10, "이익수익률 E/P"), _f("fcf_ev", 10, "FCF/EV")],
        badges=[_b("10년 매년 ROE ≥ 15%", C("", "roe15_all10", "true"))]),
    Strategy("munger", "찰리 멍거의 전략", "guru", "높은 자본수익률을 오래 유지하는 훌륭한 기업을 적정한 가격에", [
        EX_FIN, C("시가총액 ≥ $2B", "mcap", ">=", 2e9), C("ROIC 10년 중앙값 ≥ 18%", "roic_med10", ">=", 0.18),
        C("ROIC < 10% 인 해 ≤ 1년", "roic_low_n10", "<=", 1), C("매출 10년 CAGR ≥ 5%", "rev_cagr10", ">=", 0.05),
        C("3년 평균 FCF/EV ≥ 3%", "fcf_ev3", ">=", 0.03), C("10년 중 순손실 ≤ 1년", "loss_n10", "<=", 1),
        C("순부채/EBITDA ≤ 2.5", "nd_ebitda", "<=", 2.5), C("FCF 수익률 ≥ 1.5%", "fcf_yield", ">=", 0.015),
        C("EV/EBIT ≤ 40", "ey_ev", ">=", 0.025)],
        [("roic_med10", "ROIC 10년 중앙값"), ("gm_avg10", "매출총이익률 10년"), ("fcf_ev3", "FCF/EV 3년")],
        source="1994 USC 경영대학원 강연 '자본수익률이 장기 수익률을 결정한다' [V]. 공개된 정량 모델은 없음" + NOTE,
        diffs=["낮은 PER 조건은 두지 않는다 — '적정 가격의 훌륭한 기업' 원칙. 극단적 고평가(FCF 수익률 < 1.5% 또는 EV/EBIT > 40)만 탈락.",
               SKIPPED],
        factors=[_f("roic_med10", 30, "ROIC 10년 중앙값"), _f("roic_sd10", 15, "ROIC 변동성", hb=False),
                 _f("gm_avg10", 7.5, "매출총이익률 10년 평균"), _f("gm_sd10", 7.5, "매출총이익률 변동성", hb=False),
                 _f("inc_roic_x_reinv", 10, "증분 ROIC × 재투자율"), _f("rev_cagr5_fy", 5, "매출 5년 CAGR"),
                 _f("fcf_ps_cagr5", 5, "주당 FCF 5년 CAGR"), _f("fcf_ev3", 20, "3년 평균 FCF/EV")]),
    Strategy("lynch", "피터 린치의 전략", "guru", "성장률과 배당에 비해 싼 꾸준한 성장주 (PEGY)", [
        EX_FIN, C("PER > 0", "per_now", ">", 0), C("최근 5년 흑자", "profit_5y", "true"),
        C("이자부채/자본 ≤ 33% (자본 75 : 부채 25)", "debt_equity", "<=", 1 / 3), C("PEGY ≤ 1", "pegy", "<=", 1.0),
        C("EPS 5년 CAGR > 0", "eps_cagr5", ">", 0), C("EPS 5년 CAGR ≤ 50%", "eps_cagr5", "<=", 0.5)],
        [("pegy", "PEGY"), ("per_now", "PER"), ("eps_cagr5", "EPS 5년 CAGR")],
        source="『전설로 떠나는 월가의 영웅』 PEG·배당 포함 PEGY, 재고·부채·순현금 점검 [V], '자본 75 : 부채 25 가 정상' [S], PEG 1 = 적정 가격 [V]" + NOTE,
        diffs=["성장률은 EPS 5년 CAGR (린치는 미래 성장 추정을 썼다).", "업종 분류(6가지 기업 유형)는 정량화하지 않는다.", SKIPPED],
        factors=[_f("pegy", 40, "PEGY", hb=False), _f("per_rel5", 15, "PER / 5년 평균 PER", hb=False),
                 _f("debt_equity", 15, "이자부채/자본", hb=False, sec=True), _f("net_cash_mcap", 10, "순현금/시총"),
                 _f("inv_minus_rev", 10, "재고 증가율 − 매출 증가율", hb=False), _f("growth_band", 10, "성장률 10~25% 구간")],
        badges=[_b("PEGY ≤ 0.5", C("", "pegy", "<=", 0.5))]),
    Strategy("graham", "벤저민 그레이엄의 전략", "guru", "재무가 튼튼하고 이익·배당이 꾸준한 기업을 싸게 (방어적 투자자)", [
        EX_FIN, EX_UTIL, C("매출 ≥ $400M", "rev_ttm", ">=", 4e8), C("유동비율 ≥ 1.5", "current_ratio", ">=", 1.5),
        C("장기부채 ≤ 순유동자산", "nca_ltd", ">=", 1), C("7년 연속 흑자", "profit7", "true"),
        C("현재 배당 지급", "div_yield_now", ">", 0), C("3년 평균 PER ≤ 15", "ep3", ">=", 1 / 15)],
        [("ep3", "3년 평균 E/P"), ("bp", "B/P"), ("current_ratio", "유동비율")],
        source="『현명한 투자자』(4판, 1973) 14장 방어적 투자자 7기준 [V]" + NOTE,
        diffs=["원전 20년 연속 배당·10년 연속 흑자는 데이터(배당 15년·재무 2011년~)와 통과 수를 고려해 하드 필터는 완화하고, 원전 기준은 '그레이엄 엄격' 배지로 표시.",
               "원전 '매출 $1억(1971년)' 은 물가를 반영해 $4억.", SKIPPED],
        factors=[_f("ep3", 25, "3년 평균 E/P"), _f("bp", 15, "B/P", sec=True), _f("profit_streak", 15, "연속 흑자 연수"),
                 _f("div_years", 10, "연속 배당 연수"), _f("eps_cagr10", 10, "EPS 10년 CAGR"),
                 _f("current_ratio", 10, "유동비율"), _f("nca_ltd", 15, "순유동자산/장기부채")],
        badges=[_b("그레이엄 엄격 7조건", C("", "current_ratio", ">=", 2), C("", "loss_n10", "<=", 0),
                   C("", "div_years", ">=", 15), C("", "eps_cagr10", ">=", 0.029), C("", "ep3", ">=", 1 / 15),
                   C("", "per_pbr", "<=", 22.5))]),
    Strategy("ackman", "빌 애크먼의 전략", "guru", "단순하고 예측 가능하며 FCF 를 꾸준히 만드는 대형 우량주", [
        EX_FIN, EX_UTIL, C("원자재 제외", "is_commodity", "false"), C("임상 단계 바이오 제외", "is_clinical_bio", "false"),
        C("시가총액 ≥ $10B", "mcap", ">=", 1e10), C("10년 중 FCF 흑자 ≥ 8년", "fcf_pos_n10", ">=", 8),
        C("순부채/EBITDA ≤ 4", "nd_ebitda", "<=", 4), C("ROIC 10년 중앙값 ≥ 15%", "roic_med10", ">=", 0.15),
        C("FCF/EV ≥ 4%", "fcf_ev", ">=", 0.04), C("10년 순손실 없음 (예측 가능)", "loss_n10", "<=", 0),
        C("FCF 마진 ≥ 10% (현금 창출 사업)", "fcf_margin", ">=", 0.10)],
        [("fcf_ev", "FCF/EV"), ("roic_med10", "ROIC 10년 중앙값"), ("fcf_margin", "FCF 마진")],
        source="퍼싱스퀘어 투자 원칙(단순·예측 가능·FCF 창출·지배적 지위·낮은 레버리지) 투자자 프레젠테이션 [V]" + NOTE,
        diffs=["레버리지는 '과도한 부채 회피' 원칙에 따라 순부채/EBITDA ≤ 4 로 상한을 둔다.",
               "행동주의(지배구조 개선 여지)는 정량화하지 않는다.", SKIPPED],
        factors=[_f("fcf_ev", 30, "FCF/EV"), _f("roic_med10", 20, "ROIC 10년 중앙값"), _f("fcf_margin", 15, "FCF 마진", sec=True),
                 _f("rev_g_sd5", 15, "매출 성장 변동성", hb=False), _f("fcf_ni3", 10, "FCF/순이익 (3년)"),
                 _f("int_cover", 10, "이자보상배율")]),
    Strategy("oneil", "윌리엄 오닐의 전략", "guru", "이익이 급증하고 신고가 근처에서 강하게 오르는 주도주 (CAN SLIM)", [
        C("분기 EPS 전년 동기 대비 ≥ 18%", "eps_yoy_q", ">=", 0.18),
        C("분기 매출 ≥ 20% 또는 성장 가속", "rev_ok_oneil", "true"), C("3년 연속 EPS 증가", "eps_up3", "true"),
        C("EPS 3년 CAGR ≥ 20%", "eps_cagr3_fy", ">=", 0.20), C("52주 고가의 85% 이상", "high52_ratio", ">=", 0.85),
        C("RS ≥ 70", "rs", ">=", 70), C("거래대금 ≥ $5M", "dollar_volume_20d", ">=", 5e6), C("주가 ≥ $10", "close", ">=", 10)],
        [("eps_yoy_q", "분기 EPS YoY"), ("rs", "RS"), ("high52_ratio", "52주 고가 대비")],
        source="『최고의 주식 최적의 타이밍』(4판) CAN SLIM — 분기 EPS 18% 이상 [S], 25% 는 흔히 인용되는 값 [M]" + NOTE,
        diffs=["RS 는 IBD 공식이 비공개라 0.4×3개월 + 0.2×6·9·12개월 수익률의 백분위로 근사.",
               "I(기관 보유)는 13F 데이터가 필요해 생략. M(시장 방향)은 SPY 200일선으로 페이지 상단에 표시.",
               "S(유통 주식 수)·N(신제품)은 정량화하지 않는다.", SKIPPED],
        factors=[_f("rs", 25, "RS"), _f("eps_yoy_q", 20, "분기 EPS YoY"), _f("eps_accel", 10, "EPS 성장 가속"),
                 _f("eps_cagr3_fy", 10, "EPS 3년 CAGR"), _f("rev_yoy_q", 10, "분기 매출 YoY"), _f("roe", 10, "ROE"),
                 _f("high52_ratio", 10, "52주 고가 근접"), _f("updown_vol_50", 5, "상승/하락 거래량")],
        badges=[_b("분기 EPS ≥ 25%", C("", "eps_yoy_q", ">=", 0.25))]),
    Strategy("wood", "캐시 우드의 전략", "guru", "R&D 로 혁신을 만들며 매출이 빠르게 커지는 기업", [
        C("혁신 업종 또는 R&D/매출 ≥ 5%", "innov_ok", "true"), C("매출 성장률 ≥ 20%", "rev_growth", ">=", 0.20),
        C("매출 ≥ $100M", "rev_ttm", ">=", 1e8), C("매출총이익률 ≥ 40%", "gross_margin", ">=", 0.40),
        C("현금 6분기 이상 (흑자면 통과)", "runway_ok", "true"), C("주식 수 증가 ≤ 10%/년", "shares_chg1", "<=", 0.10),
        C("EV/매출 ≤ 25", "ev_s", "<=", 25), C("분기 이력 ≥ 8", "n_quarters", ">=", 8),
        C("매출 3년 CAGR ≥ 25%", "rev_cagr3", ">=", 0.25)],
        [("rev_growth", "매출 성장률"), ("rnd_ratio", "R&D/매출"), ("gross_margin", "매출총이익률")], sector_cap=None,
        source="ARK Invest 공개 리서치(파괴적 혁신 플랫폼, 5년 기대수익률 15% 허들, R&D 축소 시 비중 축소) [V]" + NOTE,
        diffs=["5년 기대수익률 15% 허들은 미래 전망치가 필요해 재현할 수 없다. 성장·R&D·밸류에이션 대비 성장으로 대신한다.",
               "혁신 업종은 SIC 코드(소프트웨어·반도체·바이오·의료기기·전기차·항공우주)로 근사.", SKIPPED],
        factors=[_f("rev_cagr3", 20, "매출 3년 CAGR"), _f("rev_growth", 15, "매출 성장률"), _f("rev_accel", 15, "매출 성장 가속"),
                 _f("rnd_ratio", 15, "R&D/매출"), _f("rnd_growth", 5, "R&D 증가율"), _f("gross_margin", 10, "매출총이익률"),
                 _f("gm_chg", 5, "매출총이익률 1년 변화"), _f("ev_s_g", 10, "EV/매출 ÷ 성장률", hb=False), _f("ret_6m", 5, "6개월 수익률")]),
    Strategy("greenberg", "글렌 그린버그의 전략", "guru", "FCF 수익률 + 성장으로 연 10% 이상 기대수익이 나오는 소수 우량주", [
        EX_FIN, C("시가총액 ≥ $2B", "mcap", ">=", 2e9), C("기대수익률(ER) ≥ 12% (FCF 10% + 성장)", "er", ">=", 0.12),
        C("5년 연속 FCF 흑자", "fcf_pos5", "true"), C("순부채/EBITDA ≤ 2", "nd_ebitda", "<=", 2),
        C("ROIC 5년 평균 ≥ 12%", "roic_avg5", ">=", 0.12), C("직전 2년 영업흑자 (턴어라운드 제외)", "op_pos2", "true")],
        [("er", "기대수익률 ER"), ("roic_avg5", "ROIC 5년"), ("fcf_yield", "FCF/시총")],
        source="Graham & Doddsville 2010 인터뷰 — 현금 제외 FCF 수익률 10% + 성장 3~4%, 2~3년 앞만 본다, 턴어라운드·테크 회피 [V]" + NOTE,
        diffs=["ER = 3년 평균 (FCF − SBC) / (시총 + 순부채) + min(매출 CAGR, 주당 FCF CAGR, 6%).",
               "테크 회피는 강제하지 않는다 (필요하면 업종을 보고 판단).", SKIPPED],
        factors=[_f("er", 40, "기대수익률 ER"), _f("fcf_margin_sd5", 15, "FCF 마진 변동성", hb=False),
                 _f("roic_avg5", 15, "ROIC 5년 평균"), _f("gm_sd10", 10, "매출총이익률 변동성", hb=False),
                 _f("shares_chg3", 10, "주식 수 3년 변화", hb=False), _f("nd_ebitda", 10, "순부채/EBITDA", hb=False)]),
    Strategy("sacerdote", "알렉스 세서도트의 전략", "guru", "매출 성장이 빨라지고 이익률이 좋아지는 기술·미디어·통신 성장주", [
        C("기술·미디어·통신 업종", "is_tmt", "true"), C("시가총액 ≥ $2B", "mcap", ">=", 2e9),
        C("거래대금 ≥ $20M", "dollar_volume_20d", ">=", 2e7), C("매출 성장률 ≥ 20%", "rev_growth", ">=", 0.20),
        C("매출 ≥ $300M", "rev_ttm", ">=", 3e8), C("영업흑자 또는 고성장 + 이익률 개선", "sac_profit_ok", "true"),
        C("FCF ≥ 매출의 −5%", "fcf_margin", ">=", -0.05), C("Rule of 40 ≥ 40%", "rule40", ">=", 0.40)],
        [("rev_growth", "매출 성장률"), ("incr_opm", "증분 영업이익률"), ("rule40", "Rule of 40")], sector_cap=None,
        source="Whale Rock Capital 인터뷰(2026) — 고성장 TMT, 최근 AI 하드웨어 비중 확대 [V]" + NOTE,
        diffs=["고성장 투자자라 P/CF 같은 저평가 필터는 두지 않는다. 매출총이익률 필터도 AI 하드웨어(TTMI·CLS 등)를 떨어뜨려 두지 않는다.",
               SKIPPED],
        factors=[_f("rev_growth", 20, "매출 성장률"), _f("rev_accel", 15, "매출 성장 가속"), _f("incr_opm", 15, "증분 영업이익률"),
                 _f("opm_trend", 10, "영업이익률 추세"), _f("rule40", 15, "Rule of 40 (SBC 조정)"), _f("rnd_ratio", 5, "R&D/매출"),
                 _f("ev_s_g", 15, "EV/매출 ÷ 성장률", hb=False), _f("ret_12_1", 5, "12-1 모멘텀")]),
    Strategy("welling", "글렌 웰링의 전략", "guru", "동종보다 이익률이 낮아 개선 여지가 큰, 싸게 거래되는 중소형주", [
        EX_FIN, EX_UTIL, C("시가총액 ≥ $1B", "mcap", ">=", 1e9), C("시가총액 ≤ $15B", "mcap", "<=", 1.5e10),
        C("매출 ≥ $500M", "rev_ttm", ">=", 5e8), C("영업현금흐름 > 0", "ocf_ttm", ">", 0), C("FCF > 0", "fcf", ">", 0),
        C("순부채/EBITDA ≤ 3", "nd_ebitda", "<=", 3), C("동종 기업 ≥ 5개", "peer_n", ">=", 5),
        C("3년 주가가 동종보다 부진", "ret3y_rel", "<", 0), C("영업이익률이 동종 중앙값보다 낮음", "opm_gap", ">", 0),
        C("EV/EBITDA 가 동종보다 쌈", "ev_ebitda_rel", "<", 1), C("FCF/시총 ≥ 5%", "fcf_yield", ">=", 0.05)],
        [("opm_gap", "영업이익률 갭"), ("ev_ebitda_rel", "상대 EV/EBITDA"), ("fcf_yield", "FCF/시총")],
        source="Engaged Capital 투자 서한·인터뷰 — 동종 대비 이익률 격차가 큰 중소형주에 관여해 개선 [S]" + NOTE,
        diffs=["개선 여지는 ROIC 수준이 아니라 동종 대비 영업이익률 격차로 본다 — '좋은 사업의 개선 여지' 원칙.",
               "지배구조(이사회·보수)는 위임장 파싱이 필요해 생략.", "동종 = SIC 앞 2자리.", SKIPPED],
        factors=[_f("opm_gap", 25, "영업이익률 갭 (동종 중앙값 − 자기)"), _f("ev_ebitda_rel", 15, "상대 EV/EBITDA", hb=False),
                 _f("fcf_yield", 15, "FCF/시총"), _f("ev_s_rel", 10, "상대 EV/매출", hb=False),
                 _f("gm_peer_pct", 10, "매출총이익률 동종 백분위"), _f("ret3y_rel", 10, "3년 상대 부진폭", hb=False),
                 _f("rev_g_sd5", 5, "매출 안정성", hb=False), _f("nd_ebitda", 5, "순부채/EBITDA", hb=False),
                 _f("net_cash_mcap", 5, "순현금/시총")]),
    Strategy("fin_quality", "금융 우량주 (버핏·멍거식)", "guru", "10년 내내 자기자본비용 이상을 번 은행·보험사를 적정 가격에", [
        C("금융업", "is_fin", "true"), EX_REIT, C("MLP·BDC 제외", "is_mlp_bdc", "false"), C("시가총액 ≥ $2B", "mcap", ">=", 2e9),
        C("10년 중 순손실 ≤ 1년", "loss_n10", "<=", 1), C("ROE 10년 평균 ≥ 10%", "roe_avg10", ">=", 0.10),
        C("ROE 10년 최저 ≥ 5%", "roe_min10", ">=", 0.05), C("ROA 10년 평균 ≥ 1%", "roa_avg10", ">=", 0.01),
        C("P/B ≤ 2.5", "pbr_now", "<=", 2.5), C("이익수익률 ≥ 6%", "ep", ">=", 0.06)],
        [("roe_avg10", "ROE 10년 평균"), ("roa_avg10", "ROA 10년 평균"), ("pbr_now", "P/B")], sector_cap=None,
        source="버크셔 주주서한의 은행 투자 논리(웰스파고 1990: 자산수익률·자기자본수익률·보수적 대출) [S], "
               "은행 업계 우량 기준 ROA 1% [S]. 버핏·멍거 13F 의 금융주 비중(27%·92%)을 반영해 별도 전략으로" + NOTE,
        diffs=["은행·보험은 ROIC·FCF·순부채가 의미 없어 다른 대가 전략에서 제외하고, 여기서 ROE·ROA·P/B 로 따로 본다.",
               "ROE 기준 10% 는 은행 자기자본비용 수준 [추론]. 대출 건전성(부실채권 비율)·효율성 비율은 XBRL 태그가 회사마다 달라 생략.",
               SKIPPED],
        factors=[_f("roe_avg10", 25, "ROE 10년 평균"), _f("roe_min10", 15, "ROE 10년 최저"), _f("roa_avg10", 15, "ROA 10년 평균"),
                 _f("ep", 20, "이익수익률 E/P"), _f("bp", 10, "B/P", sec=True), _f("eps_slope10", 10, "EPS 10년 로그 기울기"),
                 _f("div_years", 5, "연속 배당 연수")]),
    Strategy("div_value", "저평가 배당주", "income", "꾸준히 배당을 늘려온 기업이 역사적으로 높은 배당수익률 구간에 있을 때", [
        EX_REIT, C("MLP·BDC 제외", "is_mlp_bdc", "false"), C("10년 연속 배당", "div_years", ">=", 10),
        C("12년 중 배당 인상 ≥ 5회", "raises12", ">=", 5), C("5년간 배당 감소 없음", "no_cut5", "true"),
        C("12년 중 EPS 증가 ≥ 7회", "eps_up_n12", ">=", 7), C("시가총액 ≥ $2B", "mcap", ">=", 2e9),
        C("배당성향 ≤ 75% (유틸 85%)", "payout_ok", "true"), C("FCF 배당성향 ≤ 100%", "fcf_payout", "<=", 1.0),
        C("순부채/EBITDA ≤ 3.5", "nd_ebitda", "<=", 3.5), C("수익률이 10년 범위 상위 30%", "yield_pos10", ">=", 0.7)],
        [("yield_pos10", "수익률 위치"), ("div_yield_now", "배당수익률"), ("dps_ols5", "배당 5년 추세")],
        source="Weiss 『Dividends Don't Lie』 — 배당수익률의 역사적 범위로 저평가 판단, 우량 배당주 6기준 [V]" + NOTE,
        diffs=["PBR 조건은 원전 기준에 없어 두지 않는다.", "배당 이력은 야후 월별 배당 15년까지.", SKIPPED],
        factors=[_f("yield_pos10", 35, "수익률 위치 (10년 범위)"), _f("yield_rel10", 15, "수익률 / 10년 평균"),
                 _f("dps_ols5", 15, "주당배당 5년 추세"), _f("raises12", 10, "배당 인상 횟수"), _f("quality_z", 15, "품질 Z"),
                 _f("payout", 5, "배당성향", hb=False), _f("nd_ebitda", 5, "순부채/EBITDA", hb=False)],
        badges=[_b("역사적 저평가 구간", C("", "yield_pos10", ">=", 0.8))]),
    Strategy("div_high", "장기 고배당주", "income", "배당수익률이 높으면서 배당이 지속 가능한 우량 배당주", [
        EX_REIT, C("10년 연속 배당", "div_years", ">=", 10), C("배당수익률 ≥ 배당주 중앙값 × 1.3", "div_yield_x", ">=", 1.3),
        C("배당성향 > 0", "payout", ">", 0), C("배당성향 상위 5% 제외", "payout_pct", "<=", 95),
        C("배당 5년 성장 ≥ 0", "dps_cagr5", ">=", 0), C("품질 Z ≥ 50", "quality_z", ">=", 50),
        C("1년 수익률 하위 5% 제외", "ret12_pct", ">=", 5), C("FCF 배당성향 ≤ 100%", "fcf_payout", "<=", 1.0),
        C("배당 5년 성장 ≥ 3%", "dps_cagr5", ">=", 0.03), C("배당성향 ≤ 80%", "payout", "<=", 0.8),
        C("시가총액 ≥ $2B (MSCI 대·중형주)", "mcap", ">=", 2e9)],
        [("div_yield_now", "배당수익률"), ("dps_cagr5", "배당 5년 CAGR"), ("roe", "ROE")],
        source="MSCI High Dividend Yield 지수 방법론(수익률 × 1.3, 배당성향·품질·가격 하락 선별) [V], DJ US Dividend 100 [S]" + NOTE,
        diffs=["품질 Z 는 MSCI 의 ROE·부채·이익 변동성 대신 ROE·GP/A·부채비율 백분위 평균.", SKIPPED],
        factors=[_f("div_yield_now", 25, "배당수익률"), _f("dps_cagr5", 25, "주당배당 5년 CAGR"), _f("roe", 25, "ROE"),
                 _f("fcf_debt", 25, "FCF/총부채")]),
    Strategy("steady", "꾸준 성장주", "income", "10년 동안 매출과 이익이 흔들림 없이 늘어난 기업", [
        EX_FIN, C("매출 10년 CAGR ≥ 5%", "rev_cagr10", ">=", 0.05), C("EPS 10년 CAGR ≥ 5%", "eps_cagr10", ">=", 0.05),
        C("10년 중 매출 감소 ≤ 1년", "rev_down_n10", "<=", 1), C("10년 중 EPS 감소 ≤ 3년", "eps_down_n10", "<=", 3),
        C("10년 연속 흑자", "loss_n10", "<=", 0), C("피오트로스키 F ≥ 5", "fscore", ">=", 5),
        C("순부채/EBITDA ≤ 3", "nd_ebitda", "<=", 3), C("매출 로그 추세 R² ≥ 0.9", "rev_r2_10", ">=", 0.9),
        C("EPS 로그 추세 R² ≥ 0.8", "eps_r2_10", ">=", 0.8)],
        [("rev_r2_10", "매출 추세 R²"), ("rev_cagr10", "매출 10년 CAGR"), ("eps_cagr10", "EPS 10년 CAGR")],
        source="이익 안정성·품질 프리미엄 연구(피오트로스키 F, Novy-Marx 수익성, 이익 변동성) [S]" + NOTE,
        diffs=["'앞으로의 안정 성장'은 예측할 수 없어 지난 10년의 성장 일관성(로그 추세 R²)으로 대신한다.", SKIPPED],
        factors=[_f("rev_r2_10", 20, "매출 로그 추세 R²"), _f("eps_r2_10", 15, "EPS 로그 추세 R²"), _f("evar", 15, "이익 변동성", hb=False),
                 _f("rev_cagr10", 15, "매출 10년 CAGR"), _f("eps_cagr10", 15, "EPS 10년 CAGR"), _f("roic_med10", 10, "ROIC 10년 중앙값"),
                 _f("rev_up_streak", 10, "연속 매출 증가 연수")]),
    Strategy("value_quality", "저평가 우량주", "quant", "꾸준히 성장하는 우량 기업을 적정 가격에", [
        EX_FIN, C("최근 5년 흑자", "profit_5y", "true"), C("매출 성장률 > 0", "rev_growth", ">", 0), C("PER > 0", "per_now", ">", 0),
        C("PER ≤ 20", "per_now", "<=", 20), C("순부채/EBITDA ≤ 3", "nd_ebitda", "<=", 3),
        C("ROIC ≥ 15%", "roic", ">=", 0.15), C("영업이익률 5년 평균 ≥ 10%", "op_margin_avg5", ">=", 0.10),
        C("매출 5년 중 4년 이상 증가", "pos_growth_ratio5", ">=", 0.8), C("매출 5년 CAGR ≥ 7%", "rev_cagr5_fy", ">=", 0.07)],
        [("roic", "ROIC"), ("op_margin", "영업이익률"), ("ey_ev", "EBIT/EV")],
        source="한국판 저평가 우량주를 품질 50·성장 25·가격 25 점수로 재구성 [추론]" + NOTE,
        diffs=[SKIPPED],
        factors=[_f("roic", 12.5, "ROIC"), _f("op_margin", 12.5, "영업이익률", sec=True), _f("opm_sd5", 12.5, "영업이익률 변동성", hb=False),
                 _f("gp_assets", 12.5, "GP/A", sec=True), _f("rev_cagr5_fy", 25 / 3, "매출 5년 CAGR"),
                 _f("eps_slope10", 25 / 3, "EPS 로그 기울기"), _f("pos_growth_ratio5", 25 / 3, "매출 증가 연도 비율"),
                 _f("ey_ev", 12.5, "EBIT/EV"), _f("peg", 12.5, "PEG", hb=False)]),
    Strategy("multifactor", "멀티팩터 (QVM)", "quant", "품질·가치·모멘텀 세 축을 1/3씩 합친 종합 순위", [EX_REIT],
        [("gp_assets", "GP/A"), ("ep", "E/P"), ("mom_12_1v", "12-1 모멘텀/변동성")],
        source="품질(Novy-Marx GP/A, AQR QMJ)·가치·모멘텀 결합 연구 [S]" + NOTE,
        diffs=["품질·가치·모멘텀 세 축 각각의 유니버스 백분위가 모두 상위 25%(사분위) 인 종목만 후보로 (세 축 모두 좋은 종목이라는 QVM 취지).",
               "한국판 multi_factor.py(섹터 z점수) 대신 다른 전략과 같은 유니버스 백분위 엔진.",
               "주주수익률의 자사주 매입은 태그가 없어 −(희석 주식 수 1년 변화율)로 근사.", SKIPPED],
        block_floor=75,
        factors=[*[Factor(c, 100 / 18, lb, hb, sec, "Q") for c, lb, hb, sec in (
                     ("gp_assets", "GP/A", True, False), ("roic", "ROIC", True, False), ("cfo_assets", "CFO/자산", True, False),
                     ("accruals", "발생액", False, False), ("debt_ratio", "레버리지", False, True), ("evar", "이익 변동성", False, False))],
                 *[Factor(c, 200 / 33, lb, True, sec, "V") for c, lb, sec in (
                     ("ep", "E/P", False), ("cfp", "CF/P", False), ("sp", "S/P", True), ("ey_ev", "EBIT/TEV", False),
                     ("shareholder_yield", "주주수익률", False))],
                 Factor("bp", 100 / 33, "B/P", True, True, "V"), Factor("mom_12_1v", 100 / 6, "12-1 모멘텀/변동성", block="M"),
                 Factor("mom_6_1v", 100 / 6, "6-1 모멘텀/변동성", block="M")]),
]


BY_ID = {s.id: s for s in STRATEGIES}


def by_id(sid: str) -> Strategy:
    return BY_ID[sid]


def mask(m: pd.DataFrame, c: Cond) -> pd.Series:
    """조건 통과 여부. 결측은 False."""
    x = m[c.metric]
    if c.op in ("true", "false"):   # 플래그가 결측이면 탈락
        return (x == (c.op == "true")).fillna(False).astype(bool)
    if c.op == "present":
        return x.notna()
    if c.op == "between":
        lo, hi = c.value
        return ((x > lo) & (x < hi)).fillna(False).astype(bool)
    v = m[c.value] if isinstance(c.value, str) else c.value
    return OPS[c.op](x, v).fillna(False).astype(bool)


def _val(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA else x


def _basis(m: pd.DataFrame, c: Cond, t) -> str | None:
    if c.metric in ("fcf", "fcf_yield") and "fcf_src" in m and m.at[t, "fcf_src"] == "yahoo":
        return "출처: 야후"
    return None


def checks_for(m: pd.DataFrame, s: Strategy, masks: list[pd.Series]) -> dict:
    """유니버스 안 전 종목의 조건별 체크리스트."""
    out = {}
    for t in m.index:
        out[t] = [{"name": c.label, "metric": c.metric, "value": _val(m.at[t, c.metric]), "condition": c.label,
                   "pass": bool(mk.at[t]), "basis": _basis(m, c, t)} for c, mk in zip(s.conds, masks)]
    return out


def evaluate(m: pd.DataFrame, s: Strategy) -> dict:
    u = m[m[s.universe].astype(bool)]
    masks = [mask(u, c) for c in s.conds]
    keep, funnel = pd.Series(True, index=u.index), [("공통 유니버스", len(u))]
    for c, mk in zip(s.conds, masks):
        keep &= mk
        funnel.append((c.label, int(keep.sum())))
    return {"rows": u[keep], "funnel": funnel, "checks": checks_for(u, s, masks)}
