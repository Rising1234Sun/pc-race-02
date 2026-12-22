"""24-hour live execution daemon for predicted-crypto-race-02 (Python 3.13 stdlib)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

from .client import (
    ASSET_CLASS_CRYPTO,
    InstrumentSpec,
    OrderRefusedError,
    PredictedClient,
    SequenceStore,
    quantize_price,
    quantize_qty,
)
from .feeds import MarketFeed
from .strategy import PlannedAction, PortfolioSnapshot, StrategyConfig, plan_cycle

RACE_START_ISO = "2026-12-21T21:15:00Z"
RACE_END_ISO = "2026-12-22T21:15:00Z"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AuditLogger:
    def __init__(self, log_path: Path | None) -> None:
        self.log_path = log_path
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        rec = {"ts": utc_now_iso(), "event": event, **fields}
        line = json.dumps(rec, separators=(",", ":"), default=str)
        print(line, flush=True)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class RaceRunner:
    def __init__(
        self,
        client: PredictedClient,
        store: SequenceStore,
        feed: MarketFeed,
        cfg: StrategyConfig,
        handle: str,
        logger: AuditLogger,
        dry_run: bool = False,
    ) -> None:
        self.client = client
        self.store = store
        self.feed = feed
        self.cfg = cfg
        self.handle = handle
        self.logger = logger
        self.dry_run = dry_run
        self.specs: dict[str, InstrumentSpec] = {}
        self.vol_cap_cache: dict[str, tuple[float, float]] = {}
        self.window_cache: dict[str, int] = {"window_fills": 0, "orders_accepted": 0, "tagged_orders": 0}
        self.window_ts: float = 0.0
        self.stop_requested = False

    def bootstrap(self) -> None:
        self.specs = self.client.get_crypto_instruments()
        remote_seq = self.client.reconcile_max_seq(self.store.commit8)
        self.store.sync_seq_floor(remote_seq)
        self.logger.emit(
            "bootstrap",
            handle=self.handle,
            commit8=self.store.commit8,
            seq=self.store.data.get("seq", 0),
            instruments=len(self.specs),
            dry_run=self.dry_run,
        )

    def _refresh_window_gates(self) -> None:
        now = time.time()
        if now - self.window_ts < 60.0:
            return
        try:
            win = self.client.get_window(self.handle, RACE_START_ISO, RACE_END_ISO)
            gates = win.get("gates") or {}
            self.window_cache = {
                "window_fills": int(gates.get("window_fills", 0)),
                "orders_accepted": int(gates.get("orders_accepted", 0)),
                "tagged_orders": int(gates.get("tagged_orders", 0)),
            }
            self.window_ts = now
        except Exception as exc:
            self.logger.emit("window_warn", error=str(exc))

    def _build_snapshot(self) -> PortfolioSnapshot:
        acc = self.client.get_account()
        pos_items = self.client.get_positions()
        open_orders = self.client.get_orders(status="open", limit=200)
        self._refresh_window_gates()

        positions: dict[str, dict[str, float]] = {}
        for item in pos_items:
            sym = str(item["symbol"])
            qty = float(item.get("qty") or 0.0)
            if qty > 0:
                avg = float(item.get("avg_entry_price") or item.get("avg_price") or item.get("cost_basis_per_unit") or 0.0)
                if avg <= 0 and item.get("cost_basis") is not None:
                    avg = float(item["cost_basis"]) / qty
                mark = float(item.get("mark_price") or avg or 0.0)
                positions[sym] = {"qty": qty, "avg_entry": avg, "mark_price": mark}

        return PortfolioSnapshot(
            equity=float(acc.get("equity") or 0.0),
            cash=float(acc.get("cash") or 0.0),
            buying_power=float(acc.get("buying_power") or 0.0),
            positions=positions,
            open_orders=open_orders,
            window_fills=self.window_cache["window_fills"],
            orders_accepted=self.window_cache["orders_accepted"],
            tagged_orders=self.window_cache["tagged_orders"],
            now_ts=time.time(),
        )

    def _cached_vol_cap(self, symbol: str) -> float | None:
        entry = self.vol_cap_cache.get(symbol)
        if entry is None:
            return None
        cap_qty, exp_ts = entry
        if time.time() >= exp_ts:
            self.vol_cap_cache.pop(symbol, None)
            return None
        return cap_qty

    def _verify_post_accept(self, order_id: str) -> tuple[str, str]:
        if self.dry_run or not order_id:
            return "accepted", ""
        time.sleep(0.45)
        try:
            doc = self.client.get_order(order_id)
            return str(doc.get("status", "accepted")), str(doc.get("reason") or "")
        except Exception:
            return "accepted", ""

    def _send_order_once(self, order_req: dict[str, Any], reason: str, verify_async: bool = True) -> bool:
        if self.dry_run:
            self.logger.emit("dry_order", reason=reason, req=order_req)
            return True
        cid = self.store.next_client_order_id()
        req_with_id = dict(order_req, client_order_id=cid)
        resp = self.client.place_crypto_order(req_with_id)
        oid = str((resp.get("receipt") or {}).get("order_id") or (resp.get("order") or {}).get("id") or "")
        st = str((resp.get("order") or {}).get("status", "accepted"))
        if verify_async and oid and st == "accepted":
            post_st, post_reason = self._verify_post_accept(oid)
            if post_st == "rejected":
                if post_reason == "volume_cap":
                    raise OrderRefusedError("order_refused", "async volume_cap", {"reason": "volume_cap"})
                self.logger.emit(
                    "order_async_rejected",
                    cid=cid,
                    order_id=oid,
                    symbol=order_req["symbol"],
                    reason=post_reason,
                )
                return False
            st = post_st
        self.logger.emit(
            "order_ok",
            cid=cid,
            order_id=oid,
            status=st,
            symbol=order_req["symbol"],
            side=order_req["side"],
            type=order_req["type"],
            qty=order_req.get("qty"),
            notional=order_req.get("notional"),
            limit_price=order_req.get("limit_price"),
            reason=reason,
        )
        return True

    def _execute_sell_chunked(self, act: PlannedAction, spec: InstrumentSpec, max_order_usd: float = 24000.0, est_px: float = 0.0) -> None:
        if act.qty is None or act.qty <= 0:
            return
        remaining = act.qty
        attempts = 0
        max_attempts = 3 if act.kind == "limit_sell" else 12
        while remaining > 0 and attempts < max_attempts:
            attempts += 1
            cap = self._cached_vol_cap(act.symbol)
            chunk = min(remaining, cap * 0.94) if cap is not None else remaining
            if est_px > 0 and max_order_usd > 0:
                chunk = min(chunk, max_order_usd / est_px)
            q_str = quantize_qty(chunk, spec)
            if not q_str:
                break
            chunk_num = float(q_str)
            order_req: dict[str, Any] = {
                "symbol": act.symbol,
                "asset_class": ASSET_CLASS_CRYPTO,
                "side": "sell",
                "type": "limit" if act.kind == "limit_sell" else "market",
                "qty": q_str,
                "time_in_force": "gtc",
            }
            if act.kind == "limit_sell":
                if act.limit_price is None:
                    return
                p_str = quantize_price(act.limit_price, spec, round_down=False)
                if not p_str:
                    return
                order_req["limit_price"] = p_str
            try:
                ok = self._send_order_once(order_req, act.reason)
                if ok:
                    remaining -= chunk_num
                    if remaining > float(spec.min_qty) and not self.dry_run:
                        time.sleep(0.30)
                else:
                    return
            except OrderRefusedError as exc:
                if exc.reason == "volume_cap":
                    new_cap = exc.max_qty * 0.92 if exc.max_qty is not None else chunk_num * 0.45
                    self.vol_cap_cache[act.symbol] = (new_cap, time.time() + 120.0)
                    if new_cap < float(spec.min_qty):
                        self.logger.emit("sell_cap_too_small", symbol=act.symbol, cap_qty=new_cap)
                        return
                    continue
                self.logger.emit("order_err", symbol=act.symbol, reason=act.reason, error=str(exc))
                return
            except Exception as exc:
                self.logger.emit("order_err", symbol=act.symbol, reason=act.reason, error=str(exc))
                return

    def _execute_action(self, act: PlannedAction, quotes: dict[str, Any] | None = None, equity: float = 100000.0) -> None:
        if act.kind == "cancel":
            if not act.order_id:
                return
            if self.dry_run:
                self.logger.emit("dry_cancel", symbol=act.symbol, order_id=act.order_id, reason=act.reason)
                return
            try:
                self.client.cancel_order(act.order_id)
                self.logger.emit("cancel_ok", symbol=act.symbol, order_id=act.order_id, reason=act.reason)
            except Exception as exc:
                self.logger.emit("cancel_err", symbol=act.symbol, order_id=act.order_id, error=str(exc))
            return

        spec = self.specs.get(act.symbol)
        if spec is None or not spec.tradable or spec.status != "active":
            self.logger.emit("skip_untradable", symbol=act.symbol, kind=act.kind)
            return

        max_order_usd = max(5000.0, equity * 0.24)
        est_px = act.limit_price or (quotes[act.symbol].kraken_mid if quotes and act.symbol in quotes else 0.0)

        if act.kind in ("limit_sell", "market_sell"):
            self._execute_sell_chunked(act, spec, max_order_usd=max_order_usd, est_px=est_px)
            return

        min_buy_notional = 20.0 if act.reason == "min_fills_gate_shield" else 800.0
        if est_px <= 0:
            return

        if act.kind == "limit_buy":
            if act.qty is None or act.limit_price is None:
                return
            target_qty = min(act.qty, max_order_usd / est_px)
        elif act.kind == "market_buy":
            if act.notional is None or act.notional < 5.0:
                return
            # Auto-slice market buys > 24% equity into <= 24% chunks to satisfy venue per-order equity cap
            remaining_usd = act.notional
            slices = 0
            while remaining_usd >= min_buy_notional and slices < 3:
                slices += 1
                slice_usd = min(remaining_usd, max_order_usd)
                ok = self._execute_single_buy("market_buy", act.symbol, act.reason, slice_usd / est_px, est_px, None, spec, min_buy_notional)
                if not ok:
                    break
                remaining_usd -= slice_usd
                if remaining_usd >= min_buy_notional and not self.dry_run:
                    time.sleep(0.35)
            return
        else:
            return

        self._execute_single_buy("limit_buy", act.symbol, act.reason, target_qty, est_px, act.limit_price, spec, min_buy_notional)

    def _execute_single_buy(
        self,
        kind: str,
        symbol: str,
        reason: str,
        target_qty: float,
        est_px: float,
        limit_price: float | None,
        spec: InstrumentSpec,
        min_buy_notional: float,
    ) -> bool:
        for attempt in range(4):
            cap = self._cached_vol_cap(symbol)
            qty_use = min(target_qty, cap * 0.94) if cap is not None else target_qty
            if qty_use * est_px < min_buy_notional:
                if attempt > 0:
                    self.logger.emit(
                        "skip_thin_vol_cap",
                        symbol=symbol,
                        cap_qty=round(qty_use, 8),
                        cap_usd=round(qty_use * est_px, 2),
                    )
                return False

            if kind == "limit_buy":
                q_str = quantize_qty(qty_use, spec)
                p_str = quantize_price(limit_price, spec, round_down=True)  # type: ignore[arg-type]
                if not q_str or not p_str:
                    return False
                order_req: dict[str, Any] = {
                    "symbol": symbol,
                    "asset_class": ASSET_CLASS_CRYPTO,
                    "side": "buy",
                    "type": "limit",
                    "qty": q_str,
                    "limit_price": p_str,
                    "time_in_force": "gtc",
                }
                sent_qty = float(q_str)
            else:
                notional_use = qty_use * est_px
                order_req = {
                    "symbol": symbol,
                    "asset_class": ASSET_CLASS_CRYPTO,
                    "side": "buy",
                    "type": "market",
                    "notional": f"{notional_use:.2f}",
                    "time_in_force": "gtc",
                }
                sent_qty = qty_use

            try:
                tag = reason if attempt == 0 else f"{reason}_volcap"
                return self._send_order_once(order_req, tag)
            except OrderRefusedError as exc:
                if exc.reason == "volume_cap":
                    new_cap = exc.max_qty * 0.92 if exc.max_qty is not None else sent_qty * 0.45
                    ttl = 65.0 if kind == "market_buy" else 300.0
                    self.vol_cap_cache[symbol] = (new_cap, time.time() + ttl)
                    continue
                self.logger.emit("order_err", symbol=symbol, reason=reason, error=str(exc))
                return False
            except Exception as exc:
                self.logger.emit("order_err", symbol=symbol, reason=reason, error=str(exc))
                return False
        return False

    def step(self) -> None:
        snap = self._build_snapshot()
        quotes = self.feed.fetch_quotes()
        bars = self.feed.refresh_bars_if_stale()
        actions = plan_cycle(snap, quotes, bars, self.store.data, self.cfg)
        self.store.save()

        # Execute cancellations first so buying power / inventory unlocks before new orders
        cancels = [a for a in actions if a.kind == "cancel"]
        orders = [a for a in actions if a.kind != "cancel"]
        for act in cancels:
            self._execute_action(act, quotes, equity=snap.equity)
        if cancels and orders and not self.dry_run:
            time.sleep(0.45)  # allow 250ms crypto cancel delay to settle
        for act in orders:
            self._execute_action(act, quotes, equity=snap.equity)

        self.logger.emit(
            "heartbeat",
            equity=round(snap.equity, 2),
            cash=round(snap.cash, 2),
            bp=round(snap.buying_power, 2),
            positions=len(snap.positions),
            open_orders=len(snap.open_orders),
            fills=snap.window_fills,
            tagged=f"{snap.tagged_orders}/{snap.orders_accepted}",
            actions=len(actions),
        )

    def run_forever(self, interval_sec: float = 15.0, once: bool = False) -> None:
        self.bootstrap()
        while not self.stop_requested:
            t0 = time.monotonic()
            try:
                self.step()
            except Exception as exc:
                self.logger.emit("cycle_error", error=str(exc))
            if once or time.time() > self.cfg.race_end_ts + 120.0:
                break
            elapsed = time.monotonic() - t0
            sleep_s = max(2.0, interval_sec - elapsed)
            end_sleep = time.monotonic() + sleep_s
            while not self.stop_requested and time.monotonic() < end_sleep:
                time.sleep(0.5)


def main() -> int:
    base_url = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or "https://api.predicted.gg"
    )
    api_key = os.environ.get("CT_API_KEY", "").strip()
    commit8 = os.environ.get("RACE_COMMIT8", "").strip().lower()
    handle = os.environ.get("PREDICTED_AGENT_HANDLE", "").strip()
    if not api_key or not commit8 or not handle:
        print("CT_API_KEY, RACE_COMMIT8, and PREDICTED_AGENT_HANDLE are required", file=sys.stderr)
        return 1

    state_dir = Path(os.environ.get("STATE_DIR", str(Path.home() / ".config" / "pc-race-02" / "runtime")))
    state_path = state_dir / "state.json"
    log_path = state_dir / "bot.jsonl"
    interval_sec = max(8.0, float(os.environ.get("POLL_INTERVAL_SEC", "15")))
    dry_run = os.environ.get("DRY_RUN", "0") == "1"
    once = os.environ.get("ONCE", "0") == "1"

    client = PredictedClient(base_url=base_url, api_key=api_key)
    store = SequenceStore(state_path=state_path, commit8=commit8)
    feed = MarketFeed()
    cfg = StrategyConfig()
    logger = AuditLogger(log_path=log_path)
    runner = RaceRunner(client, store, feed, cfg, handle, logger, dry_run=dry_run)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.emit("signal_received", signum=signum)
        runner.stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    runner.run_forever(interval_sec=interval_sec, once=once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
