# -*- coding: utf-8 -*-
"""Tests for the TWSE daily rule-based screener (offline, mocked data)."""

import unittest
import unittest.mock
from types import SimpleNamespace

import pandas as pd

from src.services import tw_daily_screener as sc


def _frame(closes, volumes=None, opens=None):
    n = len(closes)
    idx = pd.date_range("2026-08-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": opens or [c * 0.99 for c in closes],
            "High": [c * 1.005 for c in closes],
            "Low": [c * 0.98 for c in closes],
            "Close": closes,
            "Volume": volumes or [1000.0] * n,
        },
        index=idx,
    )


def _rows():
    def row(code, name, close, value):
        return {"Code": code, "Name": name, "ClosingPrice": str(close), "TradeValue": str(value)}

    return [
        row("2330", "台積電", 2000, 80_000_000_000),
        row("2317", "鴻海", 200, 20_000_000_000),
        row("1101", "台泥", 30, 900_000_000),
        row("006208", "富邦台50", 190, 2_000_000_000),  # ETF -> excluded
        row("2485", "兆赫", 50, 900_000_000),  # 處置 -> excluded
        row("9999", "冷門股", 50, 1_000),  # illiquid
        row("1234", "雞蛋水餃股", 5, 900_000_000),  # below price floor
    ]


class CandidateFilterTest(unittest.TestCase):
    def test_filters_type_liquidity_price_and_exclusions(self):
        cands = sc.build_candidates(_rows(), {"2485"}, min_turnover=300_000_000, min_price=10, limit=10)
        self.assertEqual([c["code"] for c in cands], ["2330", "2317", "1101"])

    def test_common_stock_code(self):
        self.assertTrue(sc.is_common_stock_code("2330"))
        self.assertFalse(sc.is_common_stock_code("006208"))
        self.assertFalse(sc.is_common_stock_code("030012"))


class ScoringTest(unittest.TestCase):
    def test_uptrend_breakout_scores_higher_than_downtrend(self):
        up = [100 + i * 0.5 for i in range(60)]
        up_vol = [1000.0] * 59 + [3000.0]
        up_score = sc.score_history([c * 0.99 for c in up], up, [c * 1.001 for c in up], up_vol)
        self.assertIsNotNone(up_score)
        self.assertGreater(up_score[0], 50)
        self.assertIn("均線多頭排列", up_score[1])
        down = [130 - i * 0.5 for i in range(60)]
        self.assertIsNone(sc.score_history(down, down, down, [1000.0] * 60))

    def test_overextension_penalised(self):
        steady = [100 + i * 0.3 for i in range(60)]
        spike = steady[:-5] + [steady[-6] * (1 + 0.06 * k) for k in range(1, 6)]
        s_steady = sc.score_history(steady, steady, steady, [1000.0] * 60)[0]
        s_spike, reasons = sc.score_history(spike, spike, spike, [1000.0] * 60)
        self.assertIn("短線漲多（扣分）", reasons)
        self.assertLessEqual(s_spike, s_steady + 15)

    def test_institutional_bonus(self):
        up = [100 + i * 0.5 for i in range(60)]
        base = sc.score_history(up, up, up, [1000.0] * 60)[0]
        boosted, reasons = sc.score_history(up, up, up, [1000.0] * 60, {"total_net": 10, "trust_net": 5})
        self.assertGreater(boosted, base)
        self.assertIn("投信買超", reasons)


class ScreenPipelineTest(unittest.TestCase):
    def _download(self, codes):
        frames = {
            "2330.TW": _frame([100 + i * 0.5 for i in range(60)], [1000.0] * 59 + [3000.0]),
            "2317.TW": _frame([100 + i * 0.2 for i in range(60)]),
            "1101.TW": _frame([130 - i * 0.5 for i in range(60)]),
        }
        return pd.concat(frames, axis=1)

    def test_screen_returns_ranked_picks(self):
        result = sc.screen_tw_stocks(
            top_n=2,
            fetch_rows=_rows,
            fetch_excluded=lambda: {"2485"},
            download_history=self._download,
            institutional_lookup=lambda code, date: None,
        )
        self.assertTrue(result.ok)
        self.assertEqual([p.code for p in result.picks], ["2330.TW", "2317.TW"])
        text = sc.render_screen_section(result, fixed=["006208.TW"])
        self.assertIn("今日篩選名單", text)
        self.assertIn("不保證上漲", text)

    def test_screen_fail_open(self):
        def boom():
            raise OSError("network down")

        result = sc.screen_tw_stocks(fetch_rows=boom, fetch_excluded=set)
        self.assertFalse(result.ok)
        self.assertIn("network down", result.error)
        self.assertIn("沿用原本的 STOCK_LIST", sc.render_screen_section(result))

    def test_merge_stock_lists_dedup_fixed_first(self):
        self.assertEqual(
            sc.merge_stock_lists(["006208.TW"], ["2330.tw", "006208.TW", "2317.TW"]),
            ["006208.TW", "2330.TW", "2317.TW"],
        )


class MainOverrideTest(unittest.TestCase):
    def test_screen_success_replaces_list_with_fixed_plus_picks(self):
        import main

        cfg = SimpleNamespace(
            fixed_stock_list=["006208.TW"], tw_screener_enabled=True, tw_screener_top_n=2,
            tw_screener_min_turnover=0, tw_screener_min_price=0, stock_list=["600519"],
        )
        picks = sc.ScreenResult(picks=[sc.ScreenedStock("2330.TW", "台積電", 80, 2000.0)])
        with unittest.mock.patch.object(sc, "screen_tw_stocks", return_value=picks):
            main._apply_tw_stock_list_overrides(cfg)
        self.assertEqual(cfg.stock_list, ["006208.TW", "2330.TW"])

    def test_screen_failure_falls_back_to_stock_list(self):
        import main

        cfg = SimpleNamespace(
            fixed_stock_list=["006208.TW"], tw_screener_enabled=True, tw_screener_top_n=2,
            tw_screener_min_turnover=0, tw_screener_min_price=0, stock_list=["2317.TW"],
        )
        with unittest.mock.patch.object(sc, "screen_tw_stocks", side_effect=RuntimeError("x")):
            main._apply_tw_stock_list_overrides(cfg)
        self.assertEqual(cfg.stock_list, ["2317.TW"])  # unexpected error -> untouched
        empty = sc.ScreenResult(error="no data")
        with unittest.mock.patch.object(sc, "screen_tw_stocks", return_value=empty):
            main._apply_tw_stock_list_overrides(cfg)
        self.assertEqual(cfg.stock_list, ["006208.TW", "2317.TW"])

    def test_noop_when_unconfigured(self):
        import main

        cfg = SimpleNamespace(fixed_stock_list=[], tw_screener_enabled=False, stock_list=["600519"])
        main._apply_tw_stock_list_overrides(cfg)
        self.assertEqual(cfg.stock_list, ["600519"])


if __name__ == "__main__":
    unittest.main()
