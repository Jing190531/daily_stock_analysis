# -*- coding: utf-8 -*-
"""Rule-based daily screener for TWSE-listed stocks (今日篩選名單).

Picks the top-N common stocks that look most likely to keep rising on a
purely technical basis (trend + momentum + volume + breakout, penalising
overextension), optionally boosted by 三大法人 net buying.

Sources (free, no API key, reachable from GitHub Actions):
  - TWSE OpenAPI STOCK_DAY_ALL: universe, names, latest turnover (liquidity filter)
  - TWSE OpenAPI announcement/punish + exchangeReport/TWT85U: 處置 / 變更交易 exclusions
  - yfinance "XXXX.TW" daily history (~4 months) for the indicators
  - TWSE T86 三大法人 via the existing TwInstitutionalFetcher (optional, fail-open)

Fail-open: any failure returns an empty result so callers can fall back to the
existing STOCK_LIST. This is a technical screen, not a guarantee of returns.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

import requests

logger = logging.getLogger(__name__)

STOCK_DAY_ALL_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
PUNISH_URL = "https://openapi.twse.com.tw/v1/announcement/punish"
ALTERED_TRADING_URL = "https://openapi.twse.com.tw/v1/exchangeReport/TWT85U"
_UA = "Mozilla/5.0 (compatible; daily_stock_analysis tw screener)"

DEFAULT_TOP_N = 10
DEFAULT_MIN_TURNOVER = 300_000_000  # TWD, latest daily trade value
DEFAULT_MIN_PRICE = 10.0
DEFAULT_CANDIDATE_LIMIT = 200  # most liquid names sent to the history download
MAX_GAIN_5D_PCT = 15.0
MAX_ABOVE_MA20_PCT = 15.0

DISCLAIMER = "以上為技術面規則篩選結果，僅代表短線動能較強，不保證上漲，亦不構成投資建議。"


@dataclass
class ScreenedStock:
    code: str  # repo format, e.g. 2330.TW
    name: str
    score: float  # 0-100
    close: float
    reasons: List[str] = field(default_factory=list)


@dataclass
class ScreenResult:
    picks: List[ScreenedStock] = field(default_factory=list)
    universe_size: int = 0
    candidate_size: int = 0
    data_date: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return bool(self.picks)


def _to_float(value: Any) -> Optional[float]:
    try:
        text = str(value).replace(",", "").strip()
        if text in ("", "-", "--"):
            return None
        number = float(text)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _get_json(url: str, timeout: int = 20) -> Any:
    resp = requests.get(url, headers={"User-Agent": _UA, "Accept": "application/json"}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def is_common_stock_code(code: str) -> bool:
    """4-digit TWSE common stock (excludes ETFs 00xx, warrants, TDR, preferred)."""
    return len(code) == 4 and code.isdigit() and code[0] != "0"


def build_candidates(
    rows: Sequence[Dict[str, Any]],
    excluded: Set[str],
    *,
    min_turnover: float,
    min_price: float,
    limit: int,
) -> List[Dict[str, Any]]:
    """Liquidity / type filter on STOCK_DAY_ALL rows, most liquid first."""
    candidates = []
    for row in rows:
        code = str(row.get("Code", "")).strip()
        if not is_common_stock_code(code) or code in excluded:
            continue
        close = _to_float(row.get("ClosingPrice"))
        turnover = _to_float(row.get("TradeValue"))
        if close is None or turnover is None:
            continue
        if close < min_price or turnover < min_turnover:
            continue
        candidates.append({"code": code, "name": str(row.get("Name", "")).strip(), "turnover": turnover})
    candidates.sort(key=lambda c: c["turnover"], reverse=True)
    return candidates[:limit]


def _rsi(closes: Sequence[float], period: int = 14) -> Optional[float]:
    if len(closes) <= period:
        return None
    gains, losses = 0.0, 0.0
    for prev, cur in zip(closes[-period - 1:-1], closes[-period:]):
        diff = cur - prev
        if diff >= 0:
            gains += diff
        else:
            losses -= diff
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100.0 - 100.0 / (1.0 + rs)


_MAX_RAW = 11.0


def score_history(
    opens: Sequence[float],
    closes: Sequence[float],
    highs: Sequence[float],
    volumes: Sequence[float],
    institutional: Optional[Dict[str, Any]] = None,
) -> Optional[tuple]:
    """Return (score_0_100, reasons) or None if not eligible (needs close > MA20)."""
    if len(closes) < 30:
        return None
    close = closes[-1]
    ma5 = sum(closes[-5:]) / 5
    ma10 = sum(closes[-10:]) / 10
    ma20 = sum(closes[-20:]) / 20
    ma20_prev = sum(closes[-25:-5]) / 20
    if close <= ma20:
        return None
    raw, reasons = 0.0, []
    raw += 1.0
    reasons.append("站上月線")
    if close > ma5:
        raw += 1.0
    if ma5 > ma10 > ma20:
        raw += 1.5
        reasons.append("均線多頭排列")
    if ma20 > ma20_prev:
        raw += 0.5
    ret5 = (close / closes[-6] - 1) * 100
    ret20 = (close / closes[-21] - 1) * 100
    if 2.0 <= ret5 <= MAX_GAIN_5D_PCT:
        raw += 1.0
        reasons.append(f"5日漲 {ret5:.1f}%")
    if ret20 > 0:
        raw += 0.5
    avg_vol20 = sum(volumes[-21:-1]) / 20 if len(volumes) >= 21 else 0
    vol_ratio = volumes[-1] / avg_vol20 if avg_vol20 else 0
    if vol_ratio >= 1.5:
        raw += 1.0
        if vol_ratio >= 2.5:
            raw += 0.5
        reasons.append(f"量增 {vol_ratio:.1f} 倍")
    high20_prev = max(highs[-21:-1])
    if close > high20_prev:
        raw += 1.5
        reasons.append("突破20日高")
    elif close >= 0.98 * high20_prev:
        raw += 1.0
        reasons.append("接近20日高")
    if close > opens[-1]:
        raw += 0.5
    above_ma20 = (close / ma20 - 1) * 100
    rsi = _rsi(closes)
    if ret5 > MAX_GAIN_5D_PCT or above_ma20 > MAX_ABOVE_MA20_PCT:
        raw -= 2.0
        reasons.append("短線漲多（扣分）")
    if rsi is not None and rsi > 80:
        raw -= 1.0
        reasons.append(f"RSI {rsi:.0f} 過熱（扣分）")
    if institutional:
        total = institutional.get("total_net") or 0
        trust = institutional.get("trust_net") or 0
        if total > 0:
            raw += 0.5
            reasons.append("三大法人買超")
        if trust > 0:
            raw += 0.5
            reasons.append("投信買超")
    score = max(0.0, min(100.0, raw / _MAX_RAW * 100.0))
    return round(score, 1), reasons


def _fetch_excluded_codes() -> Set[str]:
    excluded: Set[str] = set()
    for url in (PUNISH_URL, ALTERED_TRADING_URL):
        try:
            for row in _get_json(url) or []:
                code = str(row.get("Code", "")).strip()
                if code:
                    excluded.add(code)
        except Exception as exc:  # noqa: BLE001 - optional exclusion list
            logger.info("[tw-screener] exclusion list fetch failed %s: %s", url, exc)
    return excluded


def _download_history(codes: Sequence[str]) -> Any:
    import yfinance as yf

    return yf.download(
        [f"{c}.TW" for c in codes],
        period="4mo",
        progress=False,
        group_by="ticker",
        auto_adjust=False,
        threads=True,
    )


def _institutional_lookup() -> Callable[[str, Optional[str]], Optional[Dict[str, Any]]]:
    try:
        from data_provider.tw_institutional_fetcher import TwInstitutionalFetcher

        fetcher = TwInstitutionalFetcher()
        return lambda code, date: fetcher.get_institutional_net(f"{code}.TW", date=date)
    except Exception:  # noqa: BLE001
        return lambda code, date: None


def screen_tw_stocks(
    *,
    top_n: int = DEFAULT_TOP_N,
    min_turnover: float = DEFAULT_MIN_TURNOVER,
    min_price: float = DEFAULT_MIN_PRICE,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    exclude_codes: Iterable[str] = (),
    use_institutional: bool = True,
    fetch_rows: Optional[Callable[[], Sequence[Dict[str, Any]]]] = None,
    fetch_excluded: Optional[Callable[[], Set[str]]] = None,
    download_history: Optional[Callable[[Sequence[str]], Any]] = None,
    institutional_lookup: Optional[Callable[[str, Optional[str]], Optional[Dict[str, Any]]]] = None,
) -> ScreenResult:
    """Run the screen. Never raises; result.error explains an empty result."""
    result = ScreenResult()
    try:
        rows = (fetch_rows or (lambda: _get_json(STOCK_DAY_ALL_URL)))() or []
        result.universe_size = len(rows)
        excluded = set((fetch_excluded or _fetch_excluded_codes)())
        excluded |= {str(c).split(".")[0] for c in exclude_codes}
        candidates = build_candidates(
            rows, excluded, min_turnover=min_turnover, min_price=min_price, limit=candidate_limit
        )
        result.candidate_size = len(candidates)
        if not candidates:
            result.error = "no candidates after liquidity filter"
            return result
        data = (download_history or _download_history)([c["code"] for c in candidates])
        lookup = institutional_lookup or (_institutional_lookup() if use_institutional else (lambda c, d: None))
        scored: List[ScreenedStock] = []
        for cand in candidates:
            try:
                frame = data[f"{cand['code']}.TW"].dropna(subset=["Close"])
            except Exception:  # noqa: BLE001 - missing ticker in download
                continue
            if len(frame) < 30:
                continue
            last_index = frame.index[-1]
            if result.data_date is None and hasattr(last_index, "strftime"):
                result.data_date = last_index.strftime("%Y-%m-%d")
            date_key = last_index.strftime("%Y%m%d") if hasattr(last_index, "strftime") else None
            try:
                inst = lookup(cand["code"], date_key)
            except Exception:  # noqa: BLE001
                inst = None
            outcome = score_history(
                frame["Open"].tolist(),
                frame["Close"].tolist(),
                frame["High"].tolist(),
                frame["Volume"].fillna(0).tolist(),
                inst,
            )
            if outcome is None:
                continue
            score, reasons = outcome
            scored.append(
                ScreenedStock(
                    code=f"{cand['code']}.TW",
                    name=cand["name"],
                    score=score,
                    close=float(frame["Close"].iloc[-1]),
                    reasons=reasons,
                )
            )
        scored.sort(key=lambda s: s.score, reverse=True)
        result.picks = scored[: max(0, top_n)]
        if not result.picks:
            result.error = "no stock passed the technical screen"
    except Exception as exc:  # noqa: BLE001 - fail-open by contract
        logger.warning("[tw-screener] screening failed: %s", exc)
        result.error = str(exc)
        result.picks = []
    return result


def merge_stock_lists(fixed: Sequence[str], screened: Sequence[str]) -> List[str]:
    """Fixed codes first, then screened codes, de-duplicated (case-insensitive)."""
    merged, seen = [], set()
    for code in list(fixed) + list(screened):
        key = str(code or "").strip().upper()
        if key and key not in seen:
            seen.add(key)
            merged.append(key)
    return merged


def render_screen_section(result: Optional[ScreenResult], fixed: Sequence[str] = ()) -> str:
    lines = ["## 📋 今日篩選名單", ""]
    if fixed:
        lines.append(f"- 固定追蹤：{', '.join(fixed)}")
    if result is None or not result.ok:
        reason = (result.error if result else None) or "未執行"
        lines.append(f"- 篩選資料暫缺（{reason}），本次沿用原本的 STOCK_LIST。")
        return "\n".join(lines)
    lines.append(
        f"- 資料日期：{result.data_date or '—'}；上市股票 {result.universe_size} 檔 → 流動性候選 {result.candidate_size} 檔 → 取前 {len(result.picks)} 名"
    )
    lines += ["", "| # | 股票 | 收盤 | 分數 | 主要理由 |", "| --- | --- | --- | --- | --- |"]
    for i, pick in enumerate(result.picks, 1):
        lines.append(
            f"| {i} | {pick.name}({pick.code}) | {pick.close:,.2f} | {pick.score:.0f} | {'、'.join(pick.reasons) or '—'} |"
        )
    lines += ["", f"> {DISCLAIMER}"]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - manual live check
    logging.basicConfig(level=logging.INFO)
    print(render_screen_section(screen_tw_stocks(), fixed=["006208.TW"]))
