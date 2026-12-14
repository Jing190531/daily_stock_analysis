# -*- coding: utf-8 -*-
"""Pre-market integrated forecast (開盤前情報整合預測) for Taiwan stocks.

This module is strictly additive: it never modifies the original analysis
report or its conclusions. It builds a separate section that combines

1. an overnight summary (US close: DJI / NASDAQ / SOX / TSM ADR, and the
   TAIFEX TX futures after-hours "night" session), and
2. the original report's conclusion/sentiment (per-stock results and the
   market review text),

into a rule-based opening forecast. The night session drives the tone: a big
night rally softens bearish wording (e.g. 可觀察開盤後再決定) and a big night drop
keeps or strengthens the bearish view.

Every network call fails open: missing data renders 「資料暫缺」 and the
night-session tone adjustment is skipped. Nothing here raises into the caller.
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, List, Optional, Sequence

import requests

logger = logging.getLogger(__name__)

TAIPEI_TZ = timezone(timedelta(hours=8))
TAIFEX_DOWNLOAD_URL = "https://www.taifex.com.tw/cht/3/futDataDown"
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

# (yfinance symbol, display name)
US_SYMBOLS: Sequence[tuple] = (
    ("^DJI", "道瓊工業"),
    ("^IXIC", "那斯達克"),
    ("^SOX", "費城半導體"),
    ("TSM", "台積電 ADR"),
)
# Weights for the Taiwan-relevant US signal (SOX / TSM matter most for TAIEX).
_US_WEIGHTS = {"^SOX": 0.4, "TSM": 0.4, "^IXIC": 0.2}
US_SIGNAL_THRESHOLD_PCT = 1.5

DEFAULT_BIG_MOVE_POINTS = 300
DEFAULT_MILD_MOVE_POINTS = 100

# Keyword groups (simplified + traditional) used to read the original conclusion.
STRONG_BEARISH_KEYWORDS = (
    "严禁抄底", "嚴禁抄底", "禁止抄底", "不宜抄底", "强烈看空", "強烈看空",
    "清仓", "清倉", "空仓", "空倉",
)
BEARISH_KEYWORDS = (
    "看空", "偏空", "减仓", "減倉", "減碼", "卖出", "賣出", "谨慎", "謹慎",
    "回避", "迴避", "观望", "觀望", "下跌", "破位",
)
BULLISH_KEYWORDS = (
    "看多", "偏多", "买入", "買入", "買進", "加仓", "加倉", "加碼", "强烈看多",
    "強烈看多", "突破", "反弹", "反彈",
)
_BEARISH_ADVICE = ("卖出", "賣出", "减仓", "減倉", "減碼", "看空", "清仓", "清倉", "回避", "迴避")
_BULLISH_ADVICE = ("买入", "買入", "買進", "加仓", "加倉", "加碼", "看多")


@dataclass
class UsQuote:
    symbol: str
    name: str
    close: Optional[float] = None
    change_pct: Optional[float] = None
    date: Optional[str] = None


@dataclass
class NightSession:
    trade_date: str  # TAIFEX trading date the night session belongs to (YYYY/MM/DD)
    contract_month: str
    close: float
    change_points: float
    change_pct: Optional[float] = None
    volume: Optional[int] = None
    session_start_date: Optional[str] = None  # date the session opened at 15:00


@dataclass
class OvernightSnapshot:
    us: List[UsQuote] = field(default_factory=list)
    night: Optional[NightSession] = None
    errors: List[str] = field(default_factory=list)


@dataclass
class OriginalView:
    bias: int = 0  # -2..+2
    label: str = "無原報告結論"
    strong_bearish: bool = False
    avg_score: Optional[float] = None
    stock_count: int = 0


@dataclass
class StockAdjustment:
    code: str
    name: str
    original: str
    adjusted: str


@dataclass
class PremarketForecast:
    direction: str  # 偏多 / 中性 / 偏空
    strength: str  # 強 / 中 / 弱
    advice: str
    total_score: float
    night_score: int
    us_score: int
    original: OriginalView
    night_tone: str  # big_up / mild_up / flat / mild_down / big_down / unavailable
    reasons: List[str] = field(default_factory=list)
    stock_adjustments: List[StockAdjustment] = field(default_factory=list)


# --------------------------------------------------------------------- data
def _to_float(value: Any) -> Optional[float]:
    try:
        text = str(value).replace(",", "").replace("%", "").strip()
        if text in ("", "-", "--", "NULL"):
            return None
        return float(text)
    except (TypeError, ValueError):
        return None


def fetch_us_quotes(symbols: Sequence[tuple] = US_SYMBOLS) -> List[UsQuote]:
    """Latest US close and % change vs the previous close via yfinance (fail-open)."""
    quotes = [UsQuote(symbol=s, name=n) for s, n in symbols]
    try:
        import yfinance as yf

        data = yf.download(
            [q.symbol for q in quotes],
            period="10d",
            progress=False,
            group_by="ticker",
            auto_adjust=False,
            threads=False,
        )
    except Exception as exc:  # noqa: BLE001 - fail-open by contract
        logger.warning("[premarket] US quotes download failed: %s", exc)
        return quotes
    for quote in quotes:
        try:
            closes = data[quote.symbol]["Close"].dropna()
            if len(closes) < 2:
                continue
            last, prev = float(closes.iloc[-1]), float(closes.iloc[-2])
            quote.close = last
            quote.change_pct = (last / prev - 1.0) * 100.0 if prev else None
            quote.date = closes.index[-1].strftime("%Y-%m-%d")
        except Exception as exc:  # noqa: BLE001
            logger.warning("[premarket] US quote parse failed for %s: %s", quote.symbol, exc)
    return quotes


def parse_taifex_csv(text: str) -> Optional[NightSession]:
    """Parse TAIFEX futDataDown CSV and return the latest TX after-hours session."""
    if not text or "交易日期" not in text:
        return None
    reader = csv.reader(io.StringIO(text.strip()))
    header = next(reader, None)
    if not header:
        return None
    header = [h.strip() for h in header]
    try:
        i_date = header.index("交易日期")
        i_contract = header.index("契約")
        i_month = header.index("到期月份(週別)")
        i_close = header.index("收盤價")
        i_change = header.index("漲跌價")
        i_pct = header.index("漲跌%")
        i_volume = header.index("成交量")
        i_session = header.index("交易時段")
    except ValueError:
        logger.info("[premarket] TAIFEX CSV header changed, fail-open")
        return None

    night_rows: List[list] = []
    regular_dates: List[str] = []
    for row in reader:
        if len(row) <= i_session:
            continue
        if row[i_contract].strip() != "TX" or "/" in row[i_month]:
            continue  # other products or calendar spreads
        session = row[i_session].strip()
        if session == "一般":
            regular_dates.append(row[i_date].strip())
        elif session == "盤後":
            night_rows.append(row)
    valid = [
        r for r in night_rows
        if _to_float(r[i_close]) is not None and _to_float(r[i_change]) is not None
    ]
    if not valid:
        return None
    latest_date = max(r[i_date].strip() for r in valid)
    same_day = [r for r in valid if r[i_date].strip() == latest_date]
    # Most-traded contract of that session (normally the near month).
    best = max(same_day, key=lambda r: _to_float(r[i_volume]) or 0.0)
    earlier_regular = [d for d in regular_dates if d < latest_date]
    volume = _to_float(best[i_volume])
    return NightSession(
        trade_date=latest_date,
        contract_month=best[i_month].strip(),
        close=float(_to_float(best[i_close])),
        change_points=float(_to_float(best[i_change])),
        change_pct=_to_float(best[i_pct]),
        volume=int(volume) if volume is not None else None,
        session_start_date=max(earlier_regular) if earlier_regular else None,
    )


def fetch_taifex_night_session(
    now: Optional[datetime] = None, *, timeout: int = 20
) -> Optional[NightSession]:
    """Most recent completed TX night session from TAIFEX official CSV (fail-open)."""
    now = (now or datetime.now(TAIPEI_TZ)).astimezone(TAIPEI_TZ)
    start = (now - timedelta(days=10)).strftime("%Y/%m/%d")
    end = now.strftime("%Y/%m/%d")
    try:
        resp = requests.post(
            TAIFEX_DOWNLOAD_URL,
            data={
                "down_type": "1",
                "commodity_id": "TX",
                "commodity_id2": "",
                "queryStartDate": start,
                "queryEndDate": end,
            },
            headers={"User-Agent": _UA},
            timeout=timeout,
        )
        resp.raise_for_status()
        text = resp.content.decode("cp950", errors="replace")
    except Exception as exc:  # noqa: BLE001 - fail-open by contract
        logger.warning("[premarket] TAIFEX night session fetch failed: %s", exc)
        return None
    try:
        return parse_taifex_csv(text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[premarket] TAIFEX CSV parse failed: %s", exc)
        return None


def fetch_overnight_snapshot(now: Optional[datetime] = None) -> OvernightSnapshot:
    snapshot = OvernightSnapshot()
    try:
        snapshot.us = fetch_us_quotes()
    except Exception as exc:  # noqa: BLE001
        snapshot.errors.append(f"us: {exc}")
    try:
        snapshot.night = fetch_taifex_night_session(now)
    except Exception as exc:  # noqa: BLE001
        snapshot.errors.append(f"night: {exc}")
    return snapshot


# ------------------------------------------------------------------ scoring
def _count(text: str, keywords: Iterable[str]) -> int:
    return sum(text.count(k) for k in keywords)


def _result_text(result: Any) -> str:
    parts = []
    for attr in ("trend_prediction", "operation_advice", "analysis_summary", "buy_reason", "risk_warning"):
        value = getattr(result, attr, None)
        if isinstance(value, str):
            parts.append(value)
    return " ".join(parts)


def summarize_original(results: Optional[Sequence[Any]], market_report: Optional[str]) -> OriginalView:
    """Read the original report's conclusion into a coarse bias (-2..+2)."""
    results = list(results or [])
    text = (market_report or "") + " " + " ".join(_result_text(r) for r in results)
    view = OriginalView(stock_count=len(results))
    if not text.strip():
        return view
    scores = [
        float(getattr(r, "sentiment_score"))
        for r in results
        if isinstance(getattr(r, "sentiment_score", None), (int, float))
    ]
    view.avg_score = sum(scores) / len(scores) if scores else None
    view.strong_bearish = _count(text, STRONG_BEARISH_KEYWORDS) > 0
    bias = 0
    if view.avg_score is not None:
        if view.avg_score >= 65:
            bias += 1
        elif view.avg_score <= 40:
            bias -= 1
    net = _count(text, BULLISH_KEYWORDS) - _count(text, BEARISH_KEYWORDS)
    if net >= 2:
        bias += 1
    elif net <= -2:
        bias -= 1
    if view.strong_bearish:
        bias = -2
    view.bias = max(-2, min(2, bias))
    view.label = {2: "明顯偏多", 1: "偏多", 0: "中性", -1: "偏空", -2: "強烈偏空"}[view.bias]
    return view


def night_tone(change_points: Optional[float], big: float, mild: float) -> str:
    if change_points is None:
        return "unavailable"
    if change_points >= big:
        return "big_up"
    if change_points >= mild:
        return "mild_up"
    if change_points <= -big:
        return "big_down"
    if change_points <= -mild:
        return "mild_down"
    return "flat"


_NIGHT_SCORE = {"big_up": 2, "mild_up": 1, "flat": 0, "mild_down": -1, "big_down": -2, "unavailable": 0}


def us_signal_pct(quotes: Sequence[UsQuote]) -> Optional[float]:
    weighted, total_weight = 0.0, 0.0
    for q in quotes:
        weight = _US_WEIGHTS.get(q.symbol)
        if weight and q.change_pct is not None:
            weighted += weight * q.change_pct
            total_weight += weight
    return weighted / total_weight if total_weight else None


def _stock_is_bearish(result: Any) -> bool:
    advice = f"{getattr(result, 'operation_advice', '')} {getattr(result, 'trend_prediction', '')}"
    return any(k in advice for k in _BEARISH_ADVICE)


def _stock_is_bullish(result: Any) -> bool:
    advice = f"{getattr(result, 'operation_advice', '')} {getattr(result, 'trend_prediction', '')}"
    return any(k in advice for k in _BULLISH_ADVICE) and not _stock_is_bearish(result)


def _adjust_stock(result: Any, tone: str) -> StockAdjustment:
    code = str(getattr(result, "code", ""))
    name = str(getattr(result, "name", "") or code)
    original = " / ".join(
        x for x in (str(getattr(result, "operation_advice", "") or ""), str(getattr(result, "trend_prediction", "") or "")) if x
    ) or "—"
    bearish, bullish = _stock_is_bearish(result), _stock_is_bullish(result)
    if tone == "big_up":
        adjusted = "夜盤大漲，降低看空強度：可觀察開盤後再決定" if bearish else (
            "夜盤大漲，留意開高走低，不追高" if bullish else "可觀察開盤後再決定"
        )
    elif tone == "big_down":
        adjusted = "夜盤重挫，維持看空、不抄底" if bearish else (
            "夜盤重挫，暫緩進場，等回測支撐" if bullish else "夜盤重挫，保守觀望"
        )
    elif tone == "mild_up" and bearish:
        adjusted = "夜盤偏強，看空稍降，等開盤確認"
    elif tone == "mild_down" and bullish:
        adjusted = "夜盤偏弱，進場宜分批"
    else:
        adjusted = "維持原建議"
    return StockAdjustment(code=code, name=name, original=original, adjusted=adjusted)


def build_forecast(
    snapshot: OvernightSnapshot,
    results: Optional[Sequence[Any]] = None,
    market_report: Optional[str] = None,
    *,
    big_move_points: float = DEFAULT_BIG_MOVE_POINTS,
    mild_move_points: float = DEFAULT_MILD_MOVE_POINTS,
) -> PremarketForecast:
    """Deterministic rule-based opening forecast. Works without any LLM."""
    original = summarize_original(results, market_report)
    change = snapshot.night.change_points if snapshot.night else None
    tone = night_tone(change, big_move_points, mild_move_points)
    night_score = _NIGHT_SCORE[tone]
    us_pct = us_signal_pct(snapshot.us)
    us_score = 0
    if us_pct is not None:
        if us_pct >= US_SIGNAL_THRESHOLD_PCT:
            us_score = 1
        elif us_pct <= -US_SIGNAL_THRESHOLD_PCT:
            us_score = -1

    total = 2 * night_score + us_score + original.bias
    direction = "偏多" if total >= 2 else ("偏空" if total <= -2 else "中性")
    reasons: List[str] = []

    # Night-session guards: the night session drives the tone.
    if tone == "big_up" and direction == "偏空":
        direction = "中性"
        reasons.append("夜盤大漲，空方結論降級為中性")
    if tone == "big_down" and direction == "偏多":
        direction = "中性"
        reasons.append("夜盤重挫，多方結論降級為中性")
    strength_value = abs(total)
    strength = "強" if strength_value >= 5 else ("中" if strength_value >= 3 else "弱")
    if direction == "中性":
        strength = "弱"

    pts = f"{change:+,.0f} 點" if change is not None else ""
    if tone == "unavailable":
        advice = "夜盤資料暫缺，未依夜盤調整語氣，沿用原報告結論。"
    elif tone == "big_up":
        if original.bias < 0:
            advice = f"原報告結論偏空，但台指期夜盤大漲 {pts}，空方訊號降級：可觀察開盤後再決定，不追高、也不急於殺低。"
        else:
            advice = f"台指期夜盤大漲 {pts}，開盤可能跳空走高，留意開高走低，可觀察開盤後 30 分鐘量價再決定。"
    elif tone == "big_down":
        if original.bias < 0:
            advice = f"台指期夜盤重挫 {pts}且原報告偏空，加強看空：嚴禁抄底，以減碼或空手觀望為主。"
        else:
            advice = f"台指期夜盤重挫 {pts}，看空強度提高：開盤可能跳空走低，暫不抄底，先觀察支撐是否守住。"
    elif tone == "mild_up":
        advice = f"夜盤小漲 {pts}，開盤偏穩；" + ("原報告偏空的部分可稍降強度，等開盤確認。" if original.bias < 0 else "可依原計畫操作，避免追高。")
    elif tone == "mild_down":
        advice = f"夜盤小跌 {pts}，開盤偏弱；" + ("維持原報告的保守看法。" if original.bias <= 0 else "多方操作宜分批、控制部位。")
    else:
        advice = f"夜盤持平（{pts}），開盤方向以原報告結論與美股為主。"

    if change is not None:
        reasons.append(f"台指期夜盤 {pts}（分數 {night_score:+d}，權重 x2）")
    else:
        reasons.append("台指期夜盤資料暫缺（不計分）")
    if us_pct is not None:
        reasons.append(f"美股台灣相關指標加權 {us_pct:+.2f}%（分數 {us_score:+d}）")
    else:
        reasons.append("美股資料暫缺（不計分）")
    reasons.append(f"原報告結論：{original.label}（分數 {original.bias:+d}）")

    adjustments = [_adjust_stock(r, tone) for r in (results or [])]
    return PremarketForecast(
        direction=direction,
        strength=strength,
        advice=advice,
        total_score=float(total),
        night_score=night_score,
        us_score=us_score,
        original=original,
        night_tone=tone,
        reasons=reasons,
        stock_adjustments=adjustments,
    )


# ---------------------------------------------------------------- rendering
def _fmt_pct(value: Optional[float]) -> str:
    return f"{value:+.2f}%" if value is not None else "—"


def render_overnight_summary(snapshot: OvernightSnapshot, now: Optional[datetime] = None) -> str:
    lines = ["### 🌙 隔夜消息摘要", "", "| 項目 | 收盤 | 漲跌幅 |", "| --- | --- | --- |"]
    if snapshot.us:
        for q in snapshot.us:
            if q.close is None:
                lines.append(f"| {q.name} | 資料暫缺 | — |")
            else:
                lines.append(f"| {q.name} | {q.close:,.2f} | {_fmt_pct(q.change_pct)} |")
    else:
        lines.append("| 美股收盤 | 資料暫缺 | — |")
    us_date = next((q.date for q in snapshot.us if q.date), None)
    night = snapshot.night
    lines.append("")
    if night is None:
        lines.append("- 台指期夜盤：資料暫缺")
    else:
        session = (
            f"{night.session_start_date} 15:00 ~ 次日 05:00"
            if night.session_start_date
            else f"歸屬交易日 {night.trade_date}"
        )
        lines.append(
            f"- 台指期夜盤（TX {night.contract_month}，{session}）："
            f"收盤 **{night.close:,.0f}**，漲跌 **{night.change_points:+,.0f} 點**"
            + (f"（{night.change_pct:+.2f}%）" if night.change_pct is not None else "")
        )
    if us_date:
        lines.append(f"- 美股資料日期：{us_date}（美東）")
    now = (now or datetime.now(TAIPEI_TZ)).astimezone(TAIPEI_TZ)
    if night is not None and night.trade_date == now.strftime("%Y/%m/%d") and (now.hour, now.minute) >= (13, 45):
        lines.append("- 註：此夜盤已反映於今日日盤；下一個夜盤數據需明晨 05:00 收盤後才會更新。")
    return "\n".join(lines)


def render_forecast(forecast: PremarketForecast) -> str:
    emoji = {"偏多": "🟢", "中性": "🟡", "偏空": "🔴"}.get(forecast.direction, "⚪")
    lines = [
        "### 🔮 開盤預測",
        "",
        f"- 開盤方向：{emoji} **{forecast.direction}**（強度：{forecast.strength}，綜合分數 {forecast.total_score:+.0f}）",
        f"- 操作建議：{forecast.advice}",
        "- 判斷依據：",
    ]
    lines += [f"  - {r}" for r in forecast.reasons]
    if forecast.stock_adjustments:
        lines += ["", "| 股票 | 原報告建議 | 開盤前調整 |", "| --- | --- | --- |"]
        for adj in forecast.stock_adjustments:
            lines.append(f"| {adj.name}({adj.code}) | {adj.original} | {adj.adjusted} |")
    return "\n".join(lines)


def render_premarket_section(snapshot: OvernightSnapshot, forecast: PremarketForecast) -> str:
    return "\n\n".join(
        [
            "## 🧭 開盤前情報整合預測",
            render_overnight_summary(snapshot),
            render_forecast(forecast),
            "> 本段為規則式整合預測（隔夜美股 + 台指期夜盤 + 原報告結論），不改動原報告內容，僅供參考，不構成投資建議。",
        ]
    )


def build_premarket_section(
    results: Optional[Sequence[Any]] = None,
    market_report: Optional[str] = None,
    *,
    big_move_points: float = DEFAULT_BIG_MOVE_POINTS,
    mild_move_points: float = DEFAULT_MILD_MOVE_POINTS,
    snapshot: Optional[OvernightSnapshot] = None,
) -> str:
    """Fetch overnight data, score and render. Never raises."""
    try:
        snapshot = snapshot or fetch_overnight_snapshot()
        forecast = build_forecast(
            snapshot,
            results,
            market_report,
            big_move_points=big_move_points,
            mild_move_points=mild_move_points,
        )
        return render_premarket_section(snapshot, forecast)
    except Exception as exc:  # noqa: BLE001 - never break the original report
        logger.warning("[premarket] forecast build failed: %s", exc)
        return "## 🧭 開盤前情報整合預測\n\n資料暫缺（本次未能產生開盤前預測，原報告不受影響）。"


if __name__ == "__main__":  # pragma: no cover - manual live check
    logging.basicConfig(level=logging.INFO)
    print(build_premarket_section())
