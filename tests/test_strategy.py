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
    min_rsi3: float = 50.0,
    last_5m_green: bool = False,
    tbi_5m: float = 0.0,
    ema_1h: float | None = None,
    ema_3h: float | None = None,
    bar_open: float | None = None,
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
        vol_ratio_15m=1.0,
        tbi_15m=tbi_5m,
        last_bar_green=last_5m_green,
        reclaim_1h_high=False,
        above_ema6h=False,
        above_ema24h=False,
        prev_5m_close=close,
        updated_ts=1797950000.0,
        dd_3h_hi=dd_3h_hi,
        prev_high_2_5h=close * 1.01,
        rsi_14_5m=min_rsi3,
        min_rsi3_5m=min_rsi3,
        last_5m_green=last_5m_green,
        prev_5m_red=False,
        reclaim_prev_mid=True,
        higher_low_5m=True,
        swing_low_3bar=close * 0.99,
        vol_ratio_5m=1.0,
        tbi_5m=tbi_5m,
        last_5m_bar_ms=bar_ms,
        ema_1h_5m=ema_1h if ema_1h is not None else close * 1.005,
        ema_3h_5m=ema_3h if ema_3h is not None else close * 1.010,
        bar_open_5m=bar_open if bar_open is not None else (close * 0.998 if last_5m_green else close * 1.002),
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
        self.assertEqual(len(buys), 6)
        for a in buys:
            self.assertLessEqual((a.qty or 0.0) * (a.limit_price or 0.0), 24001.0)
            self.assertLess(a.limit_price, quotes[a.symbol].kraken_mid * 0.9895)

    def test_trend_follow_leader_triggers_in_uptrend(self) -> None:
        quotes = {
            "BTC-USD": make_quote("BTC-USD", 45600.0, 0.2, lead_bps=0.5),
            "ETH-USD": make_quote("ETH-USD", 1480.0, 0.5, lead_bps=1.0),
            "SOL-USD": make_quote("SOL-USD", 57.8, 1.0, lead_bps=1.2),
        }
        bars = {
            "BTC-USD": make_bar("BTC-USD", 45600.0, ret_15m=0.003, ret_1h=0.005, ret_4h=0.015, last_5m_green=True, tbi_5m=0.20, ema_1h=45450.0, ema_3h=45200.0),
            "ETH-USD": make_bar("ETH-USD", 1480.0, ret_15m=0.005, ret_1h=0.009, ret_4h=0.016, last_5m_green=True, tbi_5m=0.18, ema_1h=1470.0, ema_3h=1460.0),
            "SOL-USD": make_bar("SOL-USD", 57.8, ret_15m=0.006, ret_1h=0.008, ret_4h=0.018, last_5m_green=True, tbi_5m=0.22, ema_1h=57.4, ema_3h=57.0),
        }
        snap = PortfolioSnapshot(
            equity=100000.0, cash=100000.0, buying_power=200000.0,
            positions={}, open_orders=[], now_ts=self.now,
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        m_buys = [a for a in acts if a.kind == "market_buy" and a.reason == "trend_follow_leader"]
        self.assertEqual(len(m_buys), 2)
        self.assertEqual({a.symbol for a in m_buys}, {"ETH-USD", "SOL-USD"})

    def test_active_dip_reversal_triggers(self) -> None:
        quotes = {
            "BTC-USD": make_quote("BTC-USD", 45000.0, 0.2, lead_bps=0.5),
            "ETH-USD": make_quote("ETH-USD", 1460.0, 0.5, lead_bps=1.0),
        }
        bars = {
            "BTC-USD": make_bar("BTC-USD", 45000.0, ret_15m=0.001),
            "ETH-USD": make_bar("ETH-USD", 1460.0, dd_3h_hi=-0.020, min_rsi3=30.0, last_5m_green=True, tbi_5m=0.12),
        }
        snap = PortfolioSnapshot(
            equity=100000.0, cash=100000.0, buying_power=200000.0,
            positions={}, open_orders=[], now_ts=self.now,
        )
        acts = plan_cycle(snap, quotes, bars, {}, self.cfg)
        self.assertTrue(any(a.kind == "market_buy" and a.symbol == "ETH-USD" and a.reason == "active_dip_reversal" for a in acts))

    def test_profit_lock_stops_new_entries_above_target(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        open_bid = {"id": "ord_b1", "client_order_id": "mf1.11111111.5", "symbol": "BTC-USD", "side": "buy", "qty": "0.5", "limit_price": "44300"}
        snap = PortfolioSnapshot(
            equity=101900.0, cash=101900.0, buying_power=203800.0,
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
            equity=94000.0, cash=94000.0, buying_power=188000.0,
            positions={}, open_orders=[bind_order], now_ts=self.now,
        )
        acts = plan_cycle(snap, quotes, bars, {"peak_equity": 100000.0}, self.cfg)
        self.assertFalse(any(a.order_id == "ord_bind" for a in acts))

    def test_tp1_breakeven_and_stop_loss_lifecycle(self) -> None:
        quotes = {"ETH-USD": make_quote("ETH-USD", 1500.0, 0.5)}
        bars = {"ETH-USD": make_bar("ETH-USD", 1500.0)}
        snap = PortfolioSnapshot(
            equity=100000.0, cash=54000.0, buying_power=108000.0,
            positions={"ETH-USD": {"qty": 30.0, "avg_entry": 1500.0, "mark_price": 1500.0}},
            open_orders=[], now_ts=self.now,
        )
        state: dict = {"pending_entry": {"ETH-USD": {"sl_pct": 0.013, "target_notional": 46000.0, "ts": self.now}}}
        acts = plan_cycle(snap, quotes, bars, state, self.cfg)
        sells = [a for a in acts if a.kind == "limit_sell"]
        self.assertEqual(len(sells), 1)
        self.assertAlmostEqual(sells[0].qty or 0.0, 9.0, places=6)

        # Price runs +0.85% -> ratchets SL to breakeven+fee (1503.75)
        quotes_up = {"ETH-USD": make_quote("ETH-USD", 1513.0, 0.5)}
        open_tp = {"id": "ord_tp1", "client_order_id": "mf1.11111111.2", "symbol": "ETH-USD", "side": "sell", "qty": "9.0", "filled_qty": "0", "limit_price": "1516.5"}
        snap_up = PortfolioSnapshot(
            equity=100390.0, cash=54000.0, buying_power=108000.0,
            positions={"ETH-USD": {"qty": 30.0, "avg_entry": 1500.0, "mark_price": 1513.0}},
            open_orders=[open_tp], now_ts=self.now + 30.0,
        )
        plan_cycle(snap_up, quotes_up, bars, state, self.cfg)
        self.assertGreaterEqual(state["positions"]["ETH-USD"]["sl"], 1503.7)

    def test_gate_shield_fires_late_when_fills_low(self) -> None:
        quotes = {"BTC-USD": make_quote("BTC-USD", 45000.0, 0.2, lead_bps=1.0)}
        bars = {"BTC-USD": make_bar("BTC-USD", 45000.0)}
        late_ts = self.cfg.race_end_ts - 7200.0
        snap = PortfolioSnapshot(
            equity=102000.0, cash=102000.0, buying_power=204000.0,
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

            client.placed.clear()
            runner._execute_action(PlannedAction("market_sell", "ETH-USD", "stop_exit", qty=11.0))
            self.assertGreaterEqual(len(client.placed), 3)
            self.assertAlmostEqual(sum(float(o["qty"]) for o in client.placed), 11.0, places=4)

    def test_market_buy_slices_under_25pct_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SequenceStore(Path(tmp) / "state.json", "abcdef12")
            client = _FakeClient(cap_qty=100.0, async_mode=False)
            runner = RaceRunner(client, store, None, StrategyConfig(), "test-agent", AuditLogger(None), dry_run=False)
            runner._verify_post_accept = lambda oid: ("accepted", "")
            runner.specs["ETH-USD"] = InstrumentSpec("ETH-USD", "active", True, Decimal("0.002"), Decimal("0.00000001"), Decimal("0.01"))
            runner._execute_action(
                PlannedAction("market_buy", "ETH-USD", "trend_follow_leader", notional=46000.0),
                quotes={"ETH-USD": make_quote("ETH-USD", 1500.0, 0.5)},
                equity=100000.0,
            )
            self.assertEqual(len(client.placed), 2)
            for o in client.placed:
                self.assertLessEqual(float(o["notional"]), 24000.01)


if __name__ == "__main__":
    unittest.main()
