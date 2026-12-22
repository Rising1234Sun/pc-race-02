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


def make_bar(sym: str, close: float, atr_pct: float = 0.0035, ret_4h: float = 0.0, ret_24h: float = 0.0, tbi: float = 0.0, green: bool = False, vol_ratio: float = 1.0, reclaim: bool = False) -> BarStats:
    return BarStats(
        symbol=sym,
        last_close=close,
        atr_5m_pct=atr_pct,
        ret_15m=0.002 if green else -0.002,
        ret_1h=-0.005,
        ret_4h=ret_4h,
        ret_24h=ret_24h,
        vol_ratio_15m=vol_ratio,
        tbi_15m=tbi,
        last_bar_green=green,
        reclaim_1h_high=reclaim,
        above_ema6h=False,
        above_ema24h=False,
        prev_5m_close=close,
        updated_ts=1797950000.0,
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
            "SUI-USD": make_quote("SUI-USD", 0.56, 3.0),
            "LTC-USD": make_quote("LTC-USD", 42.0, 2.5),
            "LINK-USD": make_quote("LINK-USD", 7.7, 3.0),
            "DOGE-USD": make_quote("DOGE-USD", 0.048, 0.2),
            "AVAX-USD": make_quote("AVAX-USD", 5.7, 2.0),
            "NEAR-USD": make_quote("NEAR-USD", 2.2, 3.5),
        }
        bars = {s: make_bar(s, q.kraken_mid) for s, q in quotes.items()}
        snap = PortfolioSnapshot(
            equity=100000.0, cash=100000.0, buying_power=200000.0,
            positions={}, open_orders=[], now_ts=self.now
        )
        state: dict = {}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        buys = [a for a in acts if a.kind == "limit_buy"]
        self.assertGreaterEqual(len(buys), 6)
        self.assertLessEqual(len(buys), 10)
        total_notional = sum((a.qty or 0.0) * (a.limit_price or 0.0) for a in buys)
        self.assertLessEqual(total_notional, 172000.0 + 1.0)
        for a in buys:
            q = quotes[a.symbol]
            self.assertLess(a.limit_price, q.kraken_mid * 0.985)

    def test_broad_bull_rally_sleeve_triggers(self) -> None:
        quotes = {
            "BTC-USD": make_quote("BTC-USD", 46000.0, 0.2, lead_bps=1.0),
            "ETH-USD": make_quote("ETH-USD", 1550.0, 0.5, lead_bps=1.5),
            "SOL-USD": make_quote("SOL-USD", 62.0, 1.5, lead_bps=2.0),
            "XRP-USD": make_quote("XRP-USD", 0.78, 0.8, lead_bps=0.5),
        }
        bars = {
            "BTC-USD": BarStats("BTC-USD", 46000.0, 0.004, 0.005, 0.010, 0.025, 0.030, 1.5, 0.16, True, True, True, True, 45900.0, self.now),
            "ETH-USD": BarStats("ETH-USD", 1550.0, 0.005, 0.006, 0.012, 0.030, 0.040, 1.6, 0.18, True, True, True, True, 1545.0, self.now),
            "SOL-USD": BarStats("SOL-USD", 62.0, 0.006, 0.008, 0.015, 0.040, 0.050, 1.8, 0.22, True, True, True, True, 61.7, self.now),
            "XRP-USD": BarStats("XRP-USD", 0.78, 0.005, 0.004, 0.009, 0.020, 0.025, 1.3, 0.15, True, True, True, True, 0.778, self.now),
        }
        snap = PortfolioSnapshot(
            equity=100000.0, cash=100000.0, buying_power=200000.0,
            positions={}, open_orders=[], now_ts=self.now
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        self.assertTrue(any(a.kind == "market_buy" and a.symbol == "SOL-USD" and a.reason == "confirmed_broad_rally" for a in acts))

    def test_never_cancels_bind_order(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        bind_order = {"id": "ord_bind", "client_order_id": "mf1:abc123", "symbol": "BTC-USD", "side": "buy", "qty": "0.0001", "limit_price": "1"}
        snap = PortfolioSnapshot(
            equity=97000.0, cash=97000.0, buying_power=194000.0,
            positions={}, open_orders=[bind_order], now_ts=self.now
        )
        state = {"peak_equity": 100000.0}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        self.assertFalse(any(a.order_id == "ord_bind" for a in acts))

    def test_tp1_tp2_and_stop_loss_lifecycle(self) -> None:
        quotes = {"ETH-USD": make_quote("ETH-USD", 1500.0, 0.5)}
        bars = {"ETH-USD": make_bar("ETH-USD", 1500.0)}
        snap = PortfolioSnapshot(
            equity=100000.0, cash=85000.0, buying_power=170000.0,
            positions={"ETH-USD": {"qty": 10.0, "avg_entry": 1500.0, "mark_price": 1500.0}},
            open_orders=[], now_ts=self.now
        )
        state: dict = {}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        sells = [a for a in acts if a.kind == "limit_sell"]
        # Uncapped runner mode: posts TP1 partial maker sell (35%) and leaves 65% uncapped for trailing stop
        self.assertEqual(len(sells), 1)
        self.assertAlmostEqual(sells[0].qty or 0.0, 3.5, places=6)
        # Also posts Tier-2 deep-wick add-on limit buy below entry
        t2_buys = [a for a in acts if a.kind == "limit_buy" and a.reason == "tier2_deep_wick_add"]
        self.assertEqual(len(t2_buys), 1)
        self.assertLess(t2_buys[0].limit_price, 1500.0)

        # Simulate price dropping below stop-loss -> cancels open TPs and market sells
        quotes_sl = {"ETH-USD": make_quote("ETH-USD", 1445.0, 0.5)}
        open_tp = {"id": "ord_tp1", "client_order_id": "mf1.11111111.2", "symbol": "ETH-USD", "side": "sell", "qty": "3.5", "filled_qty": "0", "limit_price": "1515"}
        snap_sl = PortfolioSnapshot(
            equity=99400.0, cash=85000.0, buying_power=170000.0,
            positions={"ETH-USD": {"qty": 10.0, "avg_entry": 1500.0, "mark_price": 1445.0}},
            open_orders=[open_tp], now_ts=self.now + 60.0
        )
        acts_sl = plan_cycle(snap_sl, quotes_sl, bars, state, self.cfg)
        self.assertTrue(any(a.kind == "cancel" and a.order_id == "ord_tp1" for a in acts_sl))
        self.assertTrue(any(a.kind == "market_sell" and a.symbol == "ETH-USD" for a in acts_sl))

    def test_correlated_shock_cap_pauses_bids(self) -> None:
        quotes = {
            "BTC-USD": make_quote("BTC-USD", 45000.0, 0.2),
            "ETH-USD": make_quote("ETH-USD", 1500.0, 0.5),
            "SOL-USD": make_quote("SOL-USD", 60.0, 1.5),
            "XRP-USD": make_quote("XRP-USD", 0.75, 0.8),
        }
        bars = {s: make_bar(s, q.kraken_mid) for s, q in quotes.items()}
        open_xrp_bid = {"id": "ord_xrp", "client_order_id": "mf1.11111111.3", "symbol": "XRP-USD", "side": "buy", "qty": "25000", "limit_price": "0.735"}
        snap = PortfolioSnapshot(
            equity=100000.0, cash=35000.0, buying_power=70000.0,
            positions={
                "BTC-USD": {"qty": 0.5, "avg_entry": 45000.0, "mark_price": 45000.0},
                "ETH-USD": {"qty": 15.0, "avg_entry": 1500.0, "mark_price": 1500.0},
                "SOL-USD": {"qty": 350.0, "avg_entry": 60.0, "mark_price": 60.0},
            },
            open_orders=[open_xrp_bid], now_ts=self.now
        )
        state: dict = {}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        self.assertTrue(any(a.kind == "cancel" and a.order_id == "ord_xrp" for a in acts))
        self.assertFalse(any(a.kind == "limit_buy" for a in acts))

    def test_gate_shield_fires_late_when_fills_low(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2, lead_bps=1.0)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        late_ts = self.cfg.race_end_ts - 7200.0  # 2h before deadline
        snap = PortfolioSnapshot(
            equity=100200.0, cash=100200.0, buying_power=200400.0,
            positions={}, open_orders=[], window_fills=4, now_ts=late_ts
        )
        state: dict = {}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        self.assertTrue(any(a.kind == "market_buy" and a.reason == "min_fills_gate_shield" for a in acts))

    def test_pre_deadline_flatten(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        snap = PortfolioSnapshot(
            equity=100500.0, cash=85500.0, buying_power=171000.0,
            positions={"BTC-USD": {"qty": 0.33, "avg_entry": 44500.0, "mark_price": 45000.0}},
            open_orders=[], now_ts=self.cfg.race_end_ts - 300.0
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
            runner._verify_post_accept = lambda oid: ("accepted", "")  # fast deterministic sync test
            runner.specs["ETH-USD"] = InstrumentSpec("ETH-USD", "active", True, Decimal("0.002"), Decimal("0.00000001"), Decimal("0.01"))

            # Buy 15 ETH -> sync volume_cap 5 ETH -> auto-resized <= 4.6 ETH
            runner._execute_action(PlannedAction("limit_buy", "ETH-USD", "flash_wick_bid", qty=15.0, limit_price=1460.0))
            self.assertEqual(len(client.placed), 1)
            self.assertLessEqual(float(client.placed[0]["qty"]), 5.0)
            self.assertGreater(float(client.placed[0]["qty"]), 4.0)

            # Sell 11 ETH -> auto-chunked into multiple orders totaling 11 ETH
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

            # Buy 15 ETH -> async volume_cap 4.5 -> backs off 15 -> 6.3 -> 2.7 (accepted!)
            runner._execute_action(PlannedAction("limit_buy", "ETH-USD", "flash_wick_bid", qty=15.0, limit_price=1460.0))
            self.assertEqual(len(client.placed), 1)
            self.assertLessEqual(float(client.placed[0]["qty"]), 4.5)
            self.assertGreater(float(client.placed[0]["qty"]), 2.0)

            # Sell 8 ETH -> async volume_cap 4.5 -> chunks cleanly to exit full 8 ETH
            client.placed.clear()
            runner._execute_action(PlannedAction("market_sell", "ETH-USD", "stop_exit", qty=8.0))
            self.assertGreaterEqual(len(client.placed), 3)
            self.assertAlmostEqual(sum(float(o["qty"]) for o in client.placed), 8.0, places=4)


if __name__ == "__main__":
    unittest.main()
