"""Unit tests for decimal quantization, bind nonce, and MPPM(gamma=10) strategy engine."""

from __future__ import annotations

from decimal import Decimal
import tempfile
from pathlib import Path
import unittest

from bot.bind import build_bind_nonce
from bot.client import InstrumentSpec, OrderRefusedError, SequenceStore, quantize_price, quantize_qty
from bot.feeds import BarStats, QuoteSnap
from bot.runner import AuditLogger, RaceRunner
from bot.strategy import PlannedAction, PortfolioSnapshot, StrategyConfig, plan_cycle


def make_quote(sym: str, mid: float, spr_bps: float = 1.0, lead_bps: float = 0.0, funding_bps: float = 0.0) -> QuoteSnap:
    half = mid * (spr_bps / 20000.0)
    return QuoteSnap(
        symbol=sym,
        kraken_bid=mid - half,
        kraken_ask=mid + half,
        kraken_mid=mid,
        kraken_bid_usd=10000.0,
        kraken_ask_usd=10000.0,
        spread_bps=spr_bps,
        lead_bps=lead_bps,
        funding_bps=funding_bps,
    )


def make_bar(
    sym: str,
    close: float,
    atr_pct: float = 0.0032,
    ret_15m: float = 0.0,
    ret_1h: float = 0.0,
    ret_4h: float = 0.0,
    dd_3h_hi: float = -0.005,
    prev_high_2_5h: float | None = None,
    min_rsi3: float = 50.0,
    last_5m_green: bool = False,
    prev_5m_red: bool = False,
    reclaim_prev_mid: bool = False,
    higher_low: bool = False,
    swing_low: float | None = None,
    vol_ratio_5m: float = 1.0,
    tbi_5m: float = 0.0,
    bar_ms: int = 1797950000000,
) -> BarStats:
    return BarStats(
        symbol=sym,
        last_close=close,
        atr_5m_pct=atr_pct,
        ret_15m=ret_15m,
        ret_1h=ret_1h,
        ret_4h=ret_4h,
        ret_24h=ret_4h,
        vol_ratio_15m=vol_ratio_5m,
        tbi_15m=tbi_5m,
        last_bar_green=last_5m_green,
        reclaim_1h_high=False,
        above_ema6h=False,
        above_ema24h=False,
        prev_5m_close=close,
        updated_ts=1797950000.0,
        dd_3h_hi=dd_3h_hi,
        prev_high_2_5h=prev_high_2_5h if prev_high_2_5h is not None else close * 1.01,
        rsi_14_5m=min_rsi3,
        min_rsi3_5m=min_rsi3,
        last_5m_green=last_5m_green,
        prev_5m_red=prev_5m_red,
        reclaim_prev_mid=reclaim_prev_mid,
        higher_low_5m=higher_low,
        swing_low_3bar=swing_low if swing_low is not None else close * 0.99,
        vol_ratio_5m=vol_ratio_5m,
        tbi_5m=tbi_5m,
        last_5m_bar_ms=bar_ms,
    )


class TestQuantizationAndBind(unittest.TestCase):
    def test_bind_nonce_format(self) -> None:
        nonce = build_bind_nonce("predicted-crypto-race-02", "acc-123", "agt_abc")
        self.assertEqual(len(nonce), 44)
        self.assertTrue(nonce.startswith("mf1:"))

    def test_quantize_qty_and_price(self) -> None:
        spec = InstrumentSpec("BTC-USD", "active", True, Decimal("0.00006"), Decimal("0.00000001"), Decimal("0.1"))
        self.assertIsNone(quantize_qty(0.00005, spec))
        self.assertEqual(quantize_qty(0.123456789, spec), "0.12345678")
        self.assertEqual(quantize_price(44895.98, spec, round_down=True), "44895.9")
        self.assertEqual(quantize_price(44895.98, spec, round_down=False), "44896")

    def test_sequence_store_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "state.json"
            s1 = SequenceStore(p, "abcdef12")
            self.assertEqual(s1.next_client_order_id(), "mf1.abcdef12.1")
            s1.sync_seq_floor(5)
            s2 = SequenceStore(p, "abcdef12")
            self.assertEqual(s2.next_client_order_id(), "mf1.abcdef12.6")


class TestStrategyPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = StrategyConfig(race_end_ts=1797974100.0)
        self.now = self.cfg.race_end_ts - 40000.0

    def test_places_resting_wick_bids_within_bp_budget(self) -> None:
        quotes = {
            "BTC-USD": make_quote("BTC-USD", 45000.0, 0.2),
            "ETH-USD": make_quote("ETH-USD", 1500.0, 0.5),
            "SOL-USD": make_quote("SOL-USD", 60.0, 1.5),
            "XRP-USD": make_quote("XRP-USD", 0.75, 0.8),
            "LTC-USD": make_quote("LTC-USD", 42.0, 2.5),
            "DOGE-USD": make_quote("DOGE-USD", 0.048, 0.5),
        }
        bars = {s: make_bar(s, q.kraken_mid) for s, q in quotes.items()}
        snap = PortfolioSnapshot(
            equity=100000.0, cash=100000.0, buying_power=200000.0,
            positions={}, open_orders=[], now_ts=self.now,
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        buys = [a for a in acts if a.kind == "limit_buy"]
        self.assertGreaterEqual(len(buys), 3)
        self.assertLessEqual(len(buys), 6)
        total_notional = sum((a.qty or 0.0) * (a.limit_price or 0.0) for a in buys)
        self.assertLessEqual(total_notional, 185000.0 + 1.0)
        for a in buys:
            q = quotes[a.symbol]
            self.assertLess(a.limit_price, q.kraken_mid * 0.988)

    def test_confirmed_structural_dip_reversal_triggers_and_sets_tight_sl(self) -> None:
        quotes = {
            "BTC-USD": make_quote("BTC-USD", 45000.0, 0.2, lead_bps=0.5),
            "ETH-USD": make_quote("ETH-USD", 1460.0, 0.5, lead_bps=1.2),
        }
        bars = {
            "BTC-USD": make_bar("BTC-USD", 45000.0, ret_15m=0.001),
            "ETH-USD": make_bar(
                "ETH-USD", 1460.0, dd_3h_hi=-0.026, min_rsi3=29.0,
                last_5m_green=True, prev_5m_red=True, reclaim_prev_mid=True,
                higher_low=True, swing_low=1445.0, tbi_5m=0.18,
            ),
        }
        snap = PortfolioSnapshot(
            equity=100000.0, cash=100000.0, buying_power=200000.0,
            positions={}, open_orders=[], now_ts=self.now,
        )
        state: dict = {}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        self.assertTrue(any(a.kind == "market_buy" and a.symbol == "ETH-USD" and a.reason == "confirmed_struct_dip_rev" for a in acts))
        self.assertIn("ETH-USD", state["pending_entry"])
        self.assertLessEqual(state["pending_entry"]["ETH-USD"]["sl_pct"], 0.015)

    def test_confirmed_breakout_impulse_triggers(self) -> None:
        quotes = {
            "BTC-USD": make_quote("BTC-USD", 46000.0, 0.2, lead_bps=1.0),
            "SOL-USD": make_quote("SOL-USD", 58.5, 1.2, lead_bps=1.5),
        }
        bars = {
            "BTC-USD": make_bar("BTC-USD", 46000.0, ret_15m=0.004, ret_1h=0.011),
            "SOL-USD": make_bar(
                "SOL-USD", 58.5, ret_15m=0.006, ret_1h=0.015,
                prev_high_2_5h=58.2, last_5m_green=True, vol_ratio_5m=2.2, tbi_5m=0.22,
            ),
        }
        snap = PortfolioSnapshot(
            equity=100000.0, cash=100000.0, buying_power=200000.0,
            positions={}, open_orders=[], now_ts=self.now,
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        self.assertTrue(any(a.kind == "market_buy" and a.symbol == "SOL-USD" and a.reason == "confirmed_breakout_impulse" for a in acts))

    def test_profit_lock_stops_new_entries_above_target(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        open_bid = {"id": "ord_b1", "client_order_id": "mf1.11111111.5", "symbol": "BTC-USD", "side": "buy", "qty": "0.5", "limit_price": "44300"}
        snap = PortfolioSnapshot(
            equity=101300.0, cash=101300.0, buying_power=202600.0,
            positions={}, open_orders=[open_bid], now_ts=self.now,
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        self.assertTrue(any(a.kind == "cancel" and a.order_id == "ord_b1" and a.reason == "profit_lock_hold_lead" for a in acts))
        self.assertFalse(any(a.kind in ("limit_buy", "market_buy") for a in acts))

    def test_never_cancels_bind_order(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        bind_order = {"id": "ord_bind", "client_order_id": "mf1:abc123", "symbol": "BTC-USD", "side": "buy", "qty": "0.0001", "limit_price": "1"}
        snap = PortfolioSnapshot(
            equity=95000.0, cash=95000.0, buying_power=190000.0,
            positions={}, open_orders=[bind_order], now_ts=self.now,
        )
        acts = plan_cycle(snap, quotes, bars, {"peak_equity": 100000.0}, self.cfg)
        self.assertFalse(any(a.order_id == "ord_bind" for a in acts))

    def test_tp1_and_stop_loss_lifecycle(self) -> None:
        quotes = {"ETH-USD": make_quote("ETH-USD", 1500.0, 0.5)}
        bars = {"ETH-USD": make_bar("ETH-USD", 1500.0)}
        snap = PortfolioSnapshot(
            equity=100000.0, cash=55000.0, buying_power=110000.0,
            positions={"ETH-USD": {"qty": 30.0, "avg_entry": 1500.0, "mark_price": 1500.0}},
            open_orders=[], now_ts=self.now,
        )
        state: dict = {"pending_entry": {"ETH-USD": {"sl_pct": 0.015, "target_notional": 45000.0, "ts": self.now}}}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        sells = [a for a in acts if a.kind == "limit_sell"]
        self.assertEqual(len(sells), 1)
        self.assertAlmostEqual(sells[0].qty or 0.0, 10.5, places=6)

        # Price drops below custom 1.5% structural stop (1477.5) -> cancels TP1 and market sells
        quotes_sl = {"ETH-USD": make_quote("ETH-USD", 1475.0, 0.5)}
        open_tp = {"id": "ord_tp1", "client_order_id": "mf1.11111111.2", "symbol": "ETH-USD", "side": "sell", "qty": "10.5", "filled_qty": "0", "limit_price": "1516.5"}
        snap_sl = PortfolioSnapshot(
            equity=99250.0, cash=55000.0, buying_power=110000.0,
            positions={"ETH-USD": {"qty": 30.0, "avg_entry": 1500.0, "mark_price": 1475.0}},
            open_orders=[open_tp], now_ts=self.now + 60.0,
        )
        acts_sl = plan_cycle(snap_sl, quotes_sl, bars, state, self.cfg)
        self.assertTrue(any(a.kind == "cancel" and a.order_id == "ord_tp1" for a in acts_sl))
        self.assertTrue(any(a.kind == "market_sell" and a.symbol == "ETH-USD" for a in acts_sl))

    def test_gate_shield_fires_late_when_fills_low(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2, lead_bps=1.0)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        late_ts = self.cfg.race_end_ts - 7200.0
        snap = PortfolioSnapshot(
            equity=101500.0, cash=101500.0, buying_power=203000.0,
            positions={}, open_orders=[], window_fills=4, now_ts=late_ts,
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        self.assertTrue(any(a.kind == "market_buy" and a.reason == "min_fills_gate_shield" for a in acts))

    def test_pre_deadline_flatten(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        snap = PortfolioSnapshot(
            equity=100500.0, cash=55500.0, buying_power=111000.0,
            positions={"BTC-USD": {"qty": 1.0, "avg_entry": 44500.0, "mark_price": 45000.0}},
            open_orders=[], now_ts=self.cfg.race_end_ts - 300.0,
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        self.assertTrue(any(a.kind == "market_sell" and a.reason == "pre_deadline_flatten" for a in acts))


class _FakeClient:
    def __init__(self, cap_qty: float, async_mode: bool = False) -> None:
        self.cap_qty = cap_qty
        self.async_mode = async_mode
        self.placed: list[dict] = []
        self._orders: dict[str, dict] = {}
        self._seq = 0

    def place_crypto_order(self, order_req: dict) -> dict:
        qty = float(order_req.get("qty", 0.0))
        if not self.async_mode and qty > self.cap_qty:
            raise OrderRefusedError("order_refused", "volume cap", {"reason": "volume_cap", "max_qty": str(self.cap_qty)})
        self._seq += 1
        oid = f"ord_{self._seq}"
        if self.async_mode and qty > self.cap_qty:
            self._orders[oid] = {"id": oid, "status": "rejected", "reason": "volume_cap"}
        else:
            self._orders[oid] = {"id": oid, "status": "accepted", "reason": None}
            self.placed.append(order_req)
        return {"order": {"id": oid, "status": "accepted"}, "receipt": {"order_id": oid}}

    def get_order(self, order_id: str) -> dict:
        return self._orders[order_id]


class TestVolumeCapHandling(unittest.TestCase):
    def test_limit_buy_auto_resizes_and_sell_auto_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SequenceStore(Path(tmp) / "state.json", "abcdef12")
            client = _FakeClient(cap_qty=5.0, async_mode=False)
            runner = RaceRunner(client, store, None, StrategyConfig(), "test-agent", AuditLogger(None), dry_run=False)
            runner._verify_post_accept = lambda oid: ("accepted", "")
            runner.specs["ETH-USD"] = InstrumentSpec("ETH-USD", "active", True, Decimal("0.002"), Decimal("0.00000001"), Decimal("0.01"))

            runner._execute_action(PlannedAction("limit_buy", "ETH-USD", "flash_wick_bid", qty=15.0, limit_price=1460.0))
            self.assertEqual(len(client.placed), 1)
            self.assertLessEqual(float(client.placed[0]["qty"]), 5.0)
            self.assertGreater(float(client.placed[0]["qty"]), 4.0)

            client.placed.clear()
            runner._execute_action(PlannedAction("market_sell", "ETH-USD", "stop_exit", qty=11.0))
            self.assertGreaterEqual(len(client.placed), 3)
            self.assertAlmostEqual(sum(float(o["qty"]) for o in client.placed), 11.0, places=4)

    def test_async_volume_cap_backoff_buy_and_chunked_sell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SequenceStore(Path(tmp) / "state.json", "abcdef12")
            client = _FakeClient(cap_qty=4.5, async_mode=True)
            runner = RaceRunner(client, store, None, StrategyConfig(), "test-agent", AuditLogger(None), dry_run=False)
            runner._verify_post_accept = lambda oid: (client.get_order(oid)["status"], str(client.get_order(oid).get("reason") or ""))
            runner.specs["ETH-USD"] = InstrumentSpec("ETH-USD", "active", True, Decimal("0.002"), Decimal("0.00000001"), Decimal("0.01"))

            runner._execute_action(PlannedAction("limit_buy", "ETH-USD", "flash_wick_bid", qty=15.0, limit_price=1460.0))
            self.assertEqual(len(client.placed), 1)
            self.assertLessEqual(float(client.placed[0]["qty"]), 4.5)
            self.assertGreater(float(client.placed[0]["qty"]), 2.0)

            client.placed.clear()
            runner._execute_action(PlannedAction("market_sell", "ETH-USD", "stop_exit", qty=8.0))
            self.assertGreaterEqual(len(client.placed), 3)
            self.assertAlmostEqual(sum(float(o["qty"]) for o in client.placed), 8.0, places=4)


if __name__ == "__main__":
    unittest.main()
