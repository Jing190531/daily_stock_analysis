# -*- coding: utf-8 -*-
"""Tests for the pre-market integrated forecast (rule-based, offline)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.services import premarket_forecast as pf


TAIFEX_CSV = (
    "交易日期,契約,到期月份(週別),開盤價,最高價,最低價,收盤價,漲跌價,漲跌%,成交量,結算價,未沖銷契約數,"
    "最後最佳買價,最後最佳賣價,歷史最高價,歷史最低價,是否因訊息面暫停交易,交易時段,價差對單式委託成交量\n"
    "2026/12/11,TX,202612  ,37500,37584,36480,36554,-2414,-6.19%,94863,36522,106835,36545,36557,50560,27382,,一般,,\n"
    "2026/12/11,TX,202612  ,39017,39433,37650,37695,-1273,-3.27%,55421,-,-,37675,37703,50560,27382,,盤後,,\n"
    "2026/12/14,TX,202612  ,36659,37499,36180,37301,779,2.13%,45089,-,-,37300,37329,50560,27382,,盤後,,\n"
    "2026/12/14,TX,202701  ,36792,37650,36328,37491,818,2.23%,823,-,-,37450,37484,47604,33839,,盤後,,\n"
    "2026/12/14,TX,202612/202701    ,151,153,144,150,-,-,41,-,-,150,155,207,60,,盤後,568,\n"
)


def _snapshot(change, us_pct=0.0):
    us = [
        pf.UsQuote("^DJI", "道瓊工業", 49000.0, us_pct, "2026-12-11"),
        pf.UsQuote("^IXIC", "那斯達克", 23000.0, us_pct, "2026-12-11"),
        pf.UsQuote("^SOX", "費城半導體", 9000.0, us_pct, "2026-12-11"),
        pf.UsQuote("TSM", "台積電 ADR", 330.0, us_pct, "2026-12-11"),
    ]
    night = None
    if change is not None:
        night = pf.NightSession("2026/12/14", "202612", 37000.0 + change, float(change), None, 1000, "2026/12/11")
    return pf.OvernightSnapshot(us=us, night=night)


def _stock(advice="卖出", trend="强烈看空", score=25, summary="严禁抄底，等待企稳"):
    return SimpleNamespace(
        code="2330.TW", name="台積電", operation_advice=advice, trend_prediction=trend,
        sentiment_score=score, analysis_summary=summary, buy_reason="", risk_warning="",
    )


class TaifexParseTest(unittest.TestCase):
    def test_picks_latest_night_session_most_traded_contract(self):
        night = pf.parse_taifex_csv(TAIFEX_CSV)
        self.assertIsNotNone(night)
        self.assertEqual(night.trade_date, "2026/12/14")
        self.assertEqual(night.contract_month, "202612")
        self.assertEqual(night.close, 37301)
        self.assertEqual(night.change_points, 779)
        self.assertAlmostEqual(night.change_pct, 2.13)
        self.assertEqual(night.session_start_date, "2026/12/11")

    def test_invalid_payload_returns_none(self):
        self.assertIsNone(pf.parse_taifex_csv("<html>error</html>"))
        self.assertIsNone(pf.parse_taifex_csv(""))

    def test_fetch_failure_is_fail_open(self):
        with patch.object(pf.requests, "post", side_effect=OSError("boom")):
            self.assertIsNone(pf.fetch_taifex_night_session())


class ForecastToneTest(unittest.TestCase):
    def test_big_night_rally_softens_strong_bearish_original(self):
        fc = pf.build_forecast(_snapshot(450), [_stock()], "大盘偏空，严禁抄底")
        self.assertEqual(fc.night_tone, "big_up")
        self.assertTrue(fc.original.strong_bearish)
        self.assertNotEqual(fc.direction, "偏空")
        self.assertIn("可觀察開盤後再決定", fc.advice)
        self.assertNotIn("嚴禁抄底", fc.advice)
        self.assertNotIn("強烈看空", fc.advice)
        self.assertIn("降低看空", fc.stock_adjustments[0].adjusted)

    def test_big_night_drop_keeps_or_strengthens_bearish(self):
        fc = pf.build_forecast(_snapshot(-450, -2.0), [_stock()], "严禁抄底")
        self.assertEqual(fc.direction, "偏空")
        self.assertEqual(fc.strength, "強")
        self.assertIn("加強看空", fc.advice)
        self.assertIn("維持看空", fc.stock_adjustments[0].adjusted)

    def test_big_night_drop_downgrades_bullish_original(self):
        bullish = _stock(advice="买入", trend="强烈看多", score=85, summary="突破，看多")
        fc = pf.build_forecast(_snapshot(-450, 3.0), [bullish], "看多 看多 偏多")
        self.assertNotEqual(fc.direction, "偏多")
        self.assertIn("暫緩進場", fc.stock_adjustments[0].adjusted)

    def test_thresholds_are_configurable(self):
        fc = pf.build_forecast(_snapshot(250), [_stock()], "", big_move_points=200, mild_move_points=50)
        self.assertEqual(fc.night_tone, "big_up")
        fc = pf.build_forecast(_snapshot(250), [_stock()], "")
        self.assertEqual(fc.night_tone, "mild_up")

    def test_missing_night_skips_adjustment(self):
        fc = pf.build_forecast(_snapshot(None), [_stock()], "严禁抄底")
        self.assertEqual(fc.night_tone, "unavailable")
        self.assertIn("資料暫缺", fc.advice)
        self.assertEqual(fc.stock_adjustments[0].adjusted, "維持原建議")

    def test_render_shows_data_gap(self):
        snap = pf.OvernightSnapshot(us=[pf.UsQuote("^DJI", "道瓊工業")], night=None)
        text = pf.render_premarket_section(snap, pf.build_forecast(snap))
        self.assertIn("開盤前情報整合預測", text)
        self.assertIn("資料暫缺", text)

    def test_stale_night_note_after_day_session(self):
        from datetime import datetime

        snap = _snapshot(100)
        after_close = datetime(2026, 12, 14, 18, 0, tzinfo=pf.TAIPEI_TZ)
        morning = datetime(2026, 12, 14, 8, 30, tzinfo=pf.TAIPEI_TZ)
        self.assertIn("已反映於今日日盤", pf.render_overnight_summary(snap, now=after_close))
        self.assertNotIn("已反映於今日日盤", pf.render_overnight_summary(snap, now=morning))

    def test_build_section_never_raises(self):
        with patch.object(pf, "fetch_overnight_snapshot", side_effect=RuntimeError("x")):
            text = pf.build_premarket_section([_stock()], "")
        self.assertIn("資料暫缺", text)


if __name__ == "__main__":
    unittest.main()
