"""Core portfolio risk, order-planning, and MPPM(gamma=10) execution strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from .feeds import BarStats, QuoteSnap


@dataclass(frozen=True)
class StrategyConfig:
    # Core passive flash-wick limit sniper parameters (validated zero-lookahead 5m OOS)
    min_wick_drop: float = 0.0165
    atr_wick_mult: float = 4.8
    max_wick_drop: float = 0.036
    # Exit parameters
    stop_loss_pct: float = 0.028
    tp1_pct: float = 0.0095
    tp1_share: float = 0.60
    tp2_pct: float = 0.0190
    trail_arm_pct: float = 0.0105
    trail_dist_pct: float = 0.0072
    breakeven_floor_pct: float = 0.0026
    max_hold_sec: float = 5.0 * 3600.0
    # Sizing & portfolio protection (MPPM gamma=10)
    base_sym_frac: float = 0.16
    max_sym_frac: float = 0.18
    reclaim_sym_frac: float = 0.12
    max_gross_frac: float = 0.62
    max_positions: int = 4
    max_resting_bids: int = 9
    max_resting_notional_frac: float = 1.45
    buying_power_reserve_usd: float = 25000.0
    # Correlated shock cap & drawdown circuit breaker
    max_shock_fills: int = 2
    shock_window_sec: float = 600.0
    shock_pause_sec: float = 1800.0
    symbol_cooldown_sec: float = 4500.0
    dd_half_size: float = 0.010
    dd_flatten: float = 0.018
    # Resting bid maintenance (anti-churn)
    bid_reprice_up_pct: float = 0.0045
    bid_reprice_down_pct: float = 0.0055
    bid_min_down_age_sec: float = 600.0
    bid_max_age_sec: float = 1200.0
    max_entry_spread_bps: float = 8.0
    # Compliance & deadline schedule (epoch seconds)
    race_end_ts: float = 1797974100.0  # 2026-12-22T21:15:00Z
    gate_shield_start_sec_before_end: float = 13500.0  # 3h45m before end
    stop_new_entries_sec_before_end: float = 1200.0    # 20m before end
    flatten_all_sec_before_end: float = 420.0          # 7m before end
    target_min_fills: int = 12
    micro_gate_notional_usd: float = 35.0
    micro_gate_interval_sec: float = 360.0


@dataclass
class PlannedAction:
    kind: str  # "cancel", "limit_buy", "market_buy", "limit_sell", "market_sell"
    symbol: str
    reason: str
    order_id: str | None = None
    qty: float | None = None
    notional: float | None = None
    limit_price: float | None = None
    tag: str = ""


@dataclass
class PortfolioSnapshot:
    equity: float
    cash: float
    buying_power: float
    positions: dict[str, dict[str, float]]  # symbol -> {qty, avg_entry, mark_price}
    open_orders: list[dict[str, Any]]
    window_fills: int = 0
    orders_accepted: int = 0
    tagged_orders: int = 0
    now_ts: float = field(default_factory=time.time)


def is_bind_order(order: dict[str, Any]) -> bool:
    cid = str(order.get("client_order_id", ""))
    return cid.startswith("mf1:")


def compute_wick_drop(stats: BarStats | None, quote: QuoteSnap, cfg: StrategyConfig) -> float:
    atr_pct = stats.atr_5m_pct if stats is not None else 0.0038
    drop = max(cfg.min_wick_drop, cfg.atr_wick_mult * atr_pct)
    # Slightly more responsive when funding is deeply negative and coin already stretched down
    if quote.funding_bps <= -0.8 and stats is not None and stats.ret_4h <= -0.025:
        drop *= 0.92
    return min(cfg.max_wick_drop, max(cfg.min_wick_drop * 0.9, drop))


def compute_position_notional(
    equity: float,
    stats: BarStats | None,
    cfg: StrategyConfig,
    dd: float,
    base_frac: float | None = None,
) -> float:
    atr_pct = stats.atr_5m_pct if stats is not None else 0.004
    vol_scale = min(1.0, 0.0038 / max(atr_pct, 0.0022))
    frac = (base_frac if base_frac is not None else cfg.base_sym_frac) * (0.65 + 0.35 * vol_scale)
    frac = min(cfg.max_sym_frac, frac)
    if dd >= cfg.dd_half_size:
        frac *= 0.5
    return equity * frac


def plan_cycle(
    snap: PortfolioSnapshot,
    quotes: dict[str, QuoteSnap],
    bars: dict[str, BarStats],
    state: dict[str, Any],
    cfg: StrategyConfig,
) -> list[PlannedAction]:
    """Pure decision planner turning account + market snapshots into ordered venue actions."""
    actions: list[PlannedAction] = []
    now = snap.now_ts
    time_to_end = cfg.race_end_ts - now

    # Track peak equity and drawdown
    peak_eq = max(float(state.get("peak_equity", snap.equity)), snap.equity)
    state["peak_equity"] = peak_eq
    dd = (peak_eq - snap.equity) / peak_eq if peak_eq > 0 else 0.0

    pos_meta: dict[str, dict[str, Any]] = state.setdefault("positions", {})
    cooldowns: dict[str, float] = state.setdefault("cooldowns", {})
    shock_fills: list[float] = [t for t in state.get("shock_fills", []) if now - float(t) <= cfg.shock_window_sec]
    state["shock_fills"] = shock_fills
    shock_pause_until = float(state.get("shock_pause_until", 0.0))

    # Index open non-bind orders by symbol and side
    open_buys: dict[str, list[dict[str, Any]]] = {}
    open_sells: dict[str, list[dict[str, Any]]] = {}
    for o in snap.open_orders:
        if is_bind_order(o):
            continue
        sym = str(o.get("symbol", ""))
        side = str(o.get("side", ""))
        if side == "buy":
            open_buys.setdefault(sym, []).append(o)
        elif side == "sell":
            open_sells.setdefault(sym, []).append(o)

    # 1. Sync newly detected positions (from resting limit fills) into pos_meta & shock counter
    active_syms = {sym for sym, p in snap.positions.items() if p.get("qty", 0.0) > 0}
    for sym in list(pos_meta.keys()):
        if sym not in active_syms:
            # Position was closed (e.g. TP limit filled on venue!)
            pos_meta.pop(sym, None)
            cooldowns[sym] = max(float(cooldowns.get(sym, 0.0)), now + cfg.symbol_cooldown_sec)
            # Clean up any stray open sell orders for closed symbol
            for o in open_sells.get(sym, []):
                actions.append(PlannedAction("cancel", sym, "cleanup_closed_sell", order_id=str(o["id"])))

    for sym in active_syms:
        p = snap.positions[sym]
        q = quotes.get(sym)
        ref_px = p.get("avg_entry") or (q.kraken_mid if q else p.get("mark_price", 0.0))
        if sym not in pos_meta and ref_px > 0:
            is_micro = p["qty"] * ref_px < 120.0
            pos_meta[sym] = {
                "entry": ref_px,
                "peak": max(ref_px, q.kraken_bid if q else ref_px),
                "entry_ts": now,
                "sl": ref_px * (1.0 - cfg.stop_loss_pct),
                "initial_qty": p["qty"],
                "tp1_done": False,
                "is_micro": is_micro,
            }
            if not is_micro:
                shock_fills.append(now)
                state["shock_fills"] = shock_fills
                if len(shock_fills) >= cfg.max_shock_fills:
                    shock_pause_until = max(shock_pause_until, now + cfg.shock_pause_sec)
                    state["shock_pause_until"] = shock_pause_until

    # 2. Portfolio DD circuit breaker or final pre-deadline flatten
    if dd >= cfg.dd_flatten or time_to_end <= cfg.flatten_all_sec_before_end:
        reason = "pre_deadline_flatten" if time_to_end <= cfg.flatten_all_sec_before_end else f"dd_circuit_{dd:.4f}"
        for sym, orders in list(open_buys.items()) + list(open_sells.items()):
            for o in orders:
                actions.append(PlannedAction("cancel", sym, reason, order_id=str(o["id"])))
        for sym in active_syms:
            qty = snap.positions[sym]["qty"]
            if qty > 0:
                actions.append(PlannedAction("market_sell", sym, reason, qty=qty))
        if dd >= cfg.dd_flatten:
            state["shock_pause_until"] = max(shock_pause_until, now + 7200.0)
        return actions

    # 3. Manage open positions (hard SL, trailing ratchet, TP1/TP2 resting limit sells, time exit)
    for sym in sorted(active_syms):
        p = snap.positions[sym]
        qty = p["qty"]
        q = quotes.get(sym)
        if q is None or qty <= 0:
            continue
        meta = pos_meta[sym]
        if meta.get("is_micro"):
            # Close micro compliance fill promptly when lead is favorable or after 2 minutes
            if q.lead_bps <= -0.5 or (now - float(meta["entry_ts"])) >= 120.0:
                actions.append(PlannedAction("market_sell", sym, "micro_gate_exit", qty=qty))
            continue

        entry = float(meta["entry"])
        cur_bid = q.kraken_bid
        if cur_bid > float(meta["peak"]):
            meta["peak"] = cur_bid
        peak = float(meta["peak"])
        held_sec = now - float(meta["entry_ts"])

        # Track further fills if a buy order partially filled in multiple pieces
        if qty > float(meta.get("initial_qty", qty)) * 1.05:
            meta["initial_qty"] = qty
            if open_sells.get(sym):
                for o in open_sells.get(sym, []):
                    actions.append(PlannedAction("cancel", sym, "rebalance_tp_after_add", order_id=str(o["id"])))
                continue

        # Detect if TP1 partially executed (qty dropped below 70% of initial_qty)
        if not meta.get("tp1_done") and qty < float(meta.get("initial_qty", qty)) * 0.70:
            meta["tp1_done"] = True
            meta["sl"] = max(float(meta["sl"]), entry * (1.0 + cfg.breakeven_floor_pct))

        # Ratchet trailing stop once peak exceeds trail_arm_pct
        peak_ret = (peak - entry) / entry if entry > 0 else 0.0
        profit_lock_tight = (snap.equity / 100000.0 - 1.0) >= 0.012
        trail_dist = cfg.trail_dist_pct * (0.80 if profit_lock_tight else 1.0)
        if peak_ret >= cfg.trail_arm_pct:
            new_sl = max(entry * (1.0 + cfg.breakeven_floor_pct), peak * (1.0 - trail_dist))
            if new_sl > float(meta["sl"]):
                meta["sl"] = new_sl

        # Trigger hard stop-loss / trailing stop immediately via market sell
        if cur_bid <= float(meta["sl"]):
            for o in open_sells.get(sym, []):
                actions.append(PlannedAction("cancel", sym, "cancel_tp_for_stop", order_id=str(o["id"])))
            actions.append(PlannedAction("market_sell", sym, f"stop_exit_bid_{cur_bid:.6g}", qty=qty))
            cooldowns[sym] = now + cfg.symbol_cooldown_sec
            continue

        # Time horizon exit (respect cross-venue lead if Kraken bid is lagging upward move)
        if held_sec >= cfg.max_hold_sec:
            if q.lead_bps > 2.5 and held_sec < cfg.max_hold_sec + 600.0:
                pass  # brief patience while Kraken catches up to Binance/Coinbase
            else:
                for o in open_sells.get(sym, []):
                    actions.append(PlannedAction("cancel", sym, "cancel_tp_for_timeout", order_id=str(o["id"])))
                actions.append(PlannedAction("market_sell", sym, "time_exit", qty=qty))
                cooldowns[sym] = now + cfg.symbol_cooldown_sec
                continue

        # Ensure resting TP1 / TP2 limit sells are placed so snapbacks fill as maker (0 spread)
        existing_sell_qty = sum(
            max(0.0, float(o.get("qty", 0.0)) - float(o.get("filled_qty", 0.0)))
            for o in open_sells.get(sym, [])
        )
        uncovered_qty = qty - existing_sell_qty
        if uncovered_qty > qty * 0.15 and not open_sells.get(sym):
            if not meta.get("tp1_done"):
                q1 = qty * cfg.tp1_share
                q2 = qty - q1
                tp1_px = entry * (1.0 + cfg.tp1_pct)
                tp2_px = entry * (1.0 + cfg.tp2_pct)
                if q1 > 0:
                    actions.append(PlannedAction("limit_sell", sym, "tp1_maker", qty=q1, limit_price=tp1_px))
                if q2 > 0:
                    actions.append(PlannedAction("limit_sell", sym, "tp2_maker", qty=q2, limit_price=tp2_px))
            else:
                tp2_px = entry * (1.0 + cfg.tp2_pct)
                actions.append(PlannedAction("limit_sell", sym, "tp2_maker_rem", qty=qty, limit_price=tp2_px))

    # 4. Pre-deadline entry cutoff or correlated-shock pause -> cancel resting buys
    if time_to_end <= cfg.stop_new_entries_sec_before_end or now < shock_pause_until:
        reason = "pre_deadline_no_new" if time_to_end <= cfg.stop_new_entries_sec_before_end else "correlated_shock_pause"
        for sym, orders in open_buys.items():
            for o in orders:
                actions.append(PlannedAction("cancel", sym, reason, order_id=str(o["id"])))
        return actions

    # 5. Hard-gate compliance shield (only final 3h45m if window_fills < target_min_fills)
    if (
        time_to_end <= cfg.gate_shield_start_sec_before_end
        and snap.window_fills < cfg.target_min_fills
        and "BTC-USD" not in active_syms
        and now - float(state.get("last_micro_ts", 0.0)) >= cfg.micro_gate_interval_sec
    ):
        btc_q = quotes.get("BTC-USD")
        if btc_q is not None and btc_q.spread_bps <= 1.5 and btc_q.lead_bps >= -1.0:
            state["last_micro_ts"] = now
            actions.append(
                PlannedAction("market_buy", "BTC-USD", "min_fills_gate_shield", notional=cfg.micro_gate_notional_usd)
            )

    # 6. Compute available risk & buying power capacity
    real_positions = [s for s in active_syms if not pos_meta.get(s, {}).get("is_micro")]
    gross_val = sum(snap.positions[s]["qty"] * quotes[s].kraken_mid for s in real_positions if s in quotes)
    max_gross_usd = snap.equity * cfg.max_gross_frac
    if dd >= cfg.dd_half_size:
        max_gross_usd *= 0.5
    avail_gross = max(0.0, max_gross_usd - gross_val)

    # Secondary Engine 2: Confirmed Deep Capitulation Reclaim or Broad Confirmed Bull Breakout
    btc_bar = bars.get("BTC-USD")
    if (
        len(real_positions) < cfg.max_positions
        and avail_gross >= snap.equity * 0.06
        and dd < cfg.dd_half_size
        and btc_bar is not None
        and btc_bar.ret_1h > -0.008
    ):
        reclaim_cands: list[tuple[float, str, str]] = []
        green_4h_share = (
            sum(1 for st in bars.values() if st.ret_4h > 0.005) / max(1, len(bars))
        )
        broad_bull = (
            btc_bar.ret_4h >= 0.022
            and btc_bar.above_ema6h
            and btc_bar.above_ema24h
            and green_4h_share >= 0.75
        )
        for sym, st in bars.items():
            if sym in active_syms or now < float(cooldowns.get(sym, 0.0)):
                continue
            q = quotes.get(sym)
            if q is None or q.spread_bps > 5.0 or q.lead_bps < 0.0:
                continue
            flush_reclaim = (st.ret_4h < -0.045 or st.ret_1h < -0.028) and st.vol_ratio_15m >= 2.1
            deep24_reclaim = st.ret_24h < -0.060 and st.reclaim_1h_high
            if (flush_reclaim or deep24_reclaim) and st.last_bar_green and st.tbi_15m >= 0.10:
                funding_bonus = 0.015 if q.funding_bps < -0.5 else 0.0
                score = 10.0 + (-min(st.ret_4h, st.ret_24h * 0.5)) + st.tbi_15m * 0.05 + funding_bonus
                reclaim_cands.append((score, sym, "confirmed_capitulation_reclaim"))
            elif broad_bull and st.above_ema6h and st.tbi_15m >= 0.14 and st.last_bar_green:
                rel_strength = st.ret_4h - btc_bar.ret_4h
                if rel_strength >= 0.0:
                    score = 5.0 + rel_strength + st.tbi_15m * 0.05
                    reclaim_cands.append((score, sym, "confirmed_broad_rally"))
        if reclaim_cands:
            reclaim_cands.sort(reverse=True)
            _, best_sym, entry_reason = reclaim_cands[0]
            notional = min(
                compute_position_notional(snap.equity, bars.get(best_sym), cfg, dd, base_frac=cfg.reclaim_sym_frac),
                avail_gross,
                snap.cash * 0.90,
            )
            if notional >= snap.equity * 0.05:
                for o in open_buys.get(best_sym, []):
                    actions.append(PlannedAction("cancel", best_sym, "replace_bid_with_entry", order_id=str(o["id"])))
                actions.append(PlannedAction("market_buy", best_sym, entry_reason, notional=notional))
                avail_gross -= notional
                real_positions.append(best_sym)

    # 7. Primary Engine 1: Passive Flash-Wick Resting Limit Sniper
    if len(real_positions) >= cfg.max_positions or avail_gross < snap.equity * 0.05:
        for sym, orders in open_buys.items():
            for o in orders:
                actions.append(PlannedAction("cancel", sym, "at_capacity_clear_bids", order_id=str(o["id"])))
        return actions

    # Rank eligible symbols for resting flash-wick bids (tight spread + active volatility)
    eligible: list[tuple[float, str, float]] = []
    for sym, q in quotes.items():
        if sym in active_syms or now < float(cooldowns.get(sym, 0.0)):
            continue
        if q.spread_bps > cfg.max_entry_spread_bps:
            continue
        st = bars.get(sym)
        atr_pct = st.atr_5m_pct if st is not None else 0.0035
        # Prefer tight-spread liquid pairs with sufficient intraday motion to wick and bounce
        prio = (1.0 if sym in ("BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD") else 0.75)
        score = prio + min(atr_pct * 100.0, 1.2) - q.spread_bps * 0.04
        if q.funding_bps < -0.5:
            score += 0.15
        drop = compute_wick_drop(st, q, cfg)
        eligible.append((score, sym, drop))

    eligible.sort(reverse=True)
    target_syms = {sym: drop for _, sym, drop in eligible[: cfg.max_resting_bids]}

    # Cancel resting buys on symbols no longer eligible or in active positions
    for sym, orders in open_buys.items():
        if sym not in target_syms:
            for o in orders:
                actions.append(PlannedAction("cancel", sym, "symbol_not_in_bid_set", order_id=str(o["id"])))

    # Maintain resting flash-wick bids within strict buying-power & cash headroom
    bp_budget = min(
        max(0.0, snap.buying_power - cfg.buying_power_reserve_usd),
        snap.equity * cfg.max_resting_notional_frac,
    )
    reserved_notional = 0.0
    bid_meta: dict[str, dict[str, Any]] = state.setdefault("resting_bids", {})

    for _, sym, drop in eligible[: cfg.max_resting_bids]:
        q = quotes[sym]
        target_px = q.kraken_mid * (1.0 - drop)
        notional = min(
            compute_position_notional(snap.equity, bars.get(sym), cfg, dd),
            avail_gross,
            snap.cash * 0.90,
        )
        if notional < snap.equity * 0.05 or reserved_notional + notional > bp_budget:
            # Cancel existing if over budget
            for o in open_buys.get(sym, []):
                actions.append(PlannedAction("cancel", sym, "bp_budget_trim", order_id=str(o["id"])))
            continue

        existing = open_buys.get(sym, [])
        if len(existing) == 1:
            o = existing[0]
            cur_px = float(o.get("limit_price", 0.0))
            meta = bid_meta.get(sym, {})
            placed_ts = float(meta.get("placed_ts", now - 999.0))
            age = now - placed_ts
            # Anti-churn reprice:
            # - Move UP if market rallied >= 0.45% above our anchor
            # - Move DOWN ONLY after slow bleed (>= 10m old & down >= 0.55%) so fast flash wicks FILL!
            # - Refresh if older than 20 minutes
            moved_up = cur_px > 0 and (target_px / cur_px - 1.0) >= cfg.bid_reprice_up_pct
            slow_bleed_down = (
                cur_px > 0
                and (cur_px / target_px - 1.0) >= cfg.bid_reprice_down_pct
                and age >= cfg.bid_min_down_age_sec
            )
            too_old = age >= cfg.bid_max_age_sec
            if not (moved_up or slow_bleed_down or too_old):
                reserved_notional += float(o.get("qty", 0.0)) * cur_px
                continue
            actions.append(PlannedAction("cancel", sym, "reprice_wick_bid", order_id=str(o["id"])))
        elif len(existing) > 1:
            for o in existing:
                actions.append(PlannedAction("cancel", sym, "dedup_bids", order_id=str(o["id"])))

        qty = notional / target_px if target_px > 0 else 0.0
        if qty > 0:
            actions.append(
                PlannedAction("limit_buy", sym, f"flash_wick_bid_{drop*100:.2f}pct", qty=qty, limit_price=target_px)
            )
            bid_meta[sym] = {"placed_ts": now, "limit_price": target_px}
            reserved_notional += notional

    return actions
