"""Core portfolio risk, order-planning, and MPPM(gamma=10) execution strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from .feeds import BarStats, QuoteSnap


@dataclass(frozen=True)
class StrategyConfig:
    # Engine A: Active Uptrend Leader Riding (anti-exhaustion top filter!)
    trend_btc_1h_min: float = 0.0020
    trend_btc_4h_min: float = 0.0030
    trend_btc_15m_min: float = -0.0010
    trend_sym_1h_min: float = 0.0022
    trend_sym_15m_max: float = 0.0140
    trend_max_ext_ema3h: float = 0.0155
    trend_tbi_min: float = 0.04
    # Engine B: Active Oversold Dip Reversal (calibrated for intraday -1.1%..-2.0% swing bounces)
    dip_dd_3h_min: float = 0.0135
    dip_rsi_max: float = 38.0
    dip_tbi_min: float = 0.04
    dip_btc_min_15m: float = -0.0040
    # Engine C: Passive Flash-Wick Resting Bids on idle capacity
    min_wick_drop: float = 0.0110
    atr_wick_mult: float = 3.4
    max_wick_drop: float = 0.028
    # Exit parameters: tight stop, fast breakeven lock, TP1 maker + UNCAPPED trailing runner
    stop_loss_pct: float = 0.0130
    wick_stop_loss_pct: float = 0.0220
    breakeven_arm_pct: float = 0.0075
    breakeven_floor_pct: float = 0.0025
    tp1_pct: float = 0.0110
    tp1_share: float = 0.30
    trail_arm_pct: float = 0.0100
    trail_dist_pct: float = 0.0075
    max_hold_sec: float = 6.0 * 3600.0
    # Sizing & portfolio limits (4 slots + Big-3 liquidity priority prevents volume-capped alts starving cash!)
    base_sym_frac: float = 0.24
    max_sym_frac: float = 0.24
    max_single_order_frac: float = 0.24
    active_sym_frac: float = 0.46
    max_gross_frac: float = 0.96
    max_positions: int = 4
    max_resting_bids: int = 6
    max_resting_notional_frac: float = 1.60
    buying_power_reserve_usd: float = 15000.0
    # Risk, cooldown, urgency & profit-lock shields
    max_shock_fills: int = 4
    shock_window_sec: float = 600.0
    shock_pause_sec: float = 1200.0
    symbol_cooldown_sec: float = 1200.0
    dd_half_size: float = 0.024
    dd_flatten: float = 0.048
    profit_lock_tight_pct: float = 0.0090
    profit_lock_stop_new_pct: float = 0.0180
    urgent_window_sec: float = 4.0 * 3600.0
    urgent_profit_floor: float = 0.0045
    # Resting bid maintenance
    bid_reprice_up_pct: float = 0.0045
    bid_reprice_down_pct: float = 0.0070
    bid_min_down_age_sec: float = 900.0
    bid_max_age_sec: float = 1500.0
    max_entry_spread_bps: float = 6.0
    # Volume-cap entry top-up window
    topup_window_sec: float = 180.0
    topup_max_chase_pct: float = 0.0030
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
    atr_pct = stats.atr_5m_pct if stats is not None else 0.0034
    drop = max(cfg.min_wick_drop, cfg.atr_wick_mult * atr_pct)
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
    frac = base_frac if base_frac is not None else cfg.base_sym_frac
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

    peak_eq = max(float(state.get("peak_equity", snap.equity)), snap.equity)
    state["peak_equity"] = peak_eq
    dd = (peak_eq - snap.equity) / peak_eq if peak_eq > 0 else 0.0
    profit_pct = (snap.equity / 100000.0) - 1.0

    pos_meta: dict[str, dict[str, Any]] = state.setdefault("positions", {})
    cooldowns: dict[str, float] = state.setdefault("cooldowns", {})
    pending_entry: dict[str, dict[str, Any]] = state.setdefault("pending_entry", {})
    bar_acted: dict[str, int] = state.setdefault("bar_acted", {})
    shock_fills: list[float] = [t for t in state.get("shock_fills", []) if now - float(t) <= cfg.shock_window_sec]
    state["shock_fills"] = shock_fills
    shock_pause_until = float(state.get("shock_pause_until", 0.0))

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

    # 1. Sync positions into pos_meta
    active_syms = {sym for sym, p in snap.positions.items() if p.get("qty", 0.0) > 0}
    for sym in list(pos_meta.keys()):
        if sym not in active_syms:
            pos_meta.pop(sym, None)
            pending_entry.pop(sym, None)
            cooldowns[sym] = max(float(cooldowns.get(sym, 0.0)), now + cfg.symbol_cooldown_sec)
            for o in open_sells.get(sym, []):
                actions.append(PlannedAction("cancel", sym, "cleanup_closed_sell", order_id=str(o["id"])))

    for sym in active_syms:
        p = snap.positions[sym]
        q = quotes.get(sym)
        ref_px = p.get("avg_entry") or (q.kraken_mid if q else p.get("mark_price", 0.0))
        if sym not in pos_meta and ref_px > 0:
            is_micro = p["qty"] * ref_px < 120.0
            pend = pending_entry.get(sym, {})
            sl_pct = float(pend.get("sl_pct", cfg.wick_stop_loss_pct))
            target_notional = float(pend.get("target_notional", 0.0))
            pos_meta[sym] = {
                "entry": ref_px,
                "peak": max(ref_px, q.kraken_bid if q else ref_px),
                "entry_ts": now,
                "sl_pct": sl_pct,
                "sl": ref_px * (1.0 - sl_pct),
                "initial_qty": p["qty"],
                "target_notional": target_notional,
                "tp1_done": False,
                "is_micro": is_micro,
            }
            if not is_micro:
                shock_fills.append(now)
                state["shock_fills"] = shock_fills
                if len(shock_fills) >= cfg.max_shock_fills:
                    shock_pause_until = max(shock_pause_until, now + cfg.shock_pause_sec)
                    state["shock_pause_until"] = shock_pause_until

    # 2. Portfolio DD circuit breaker or pre-deadline flatten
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
            state["shock_pause_until"] = max(shock_pause_until, now + 5400.0)
        return actions

    # 3. Manage open positions (tight SL, fast breakeven ratchet, TP1 partial maker, uncapped trailing runner)
    for sym in sorted(active_syms):
        p = snap.positions[sym]
        qty = p["qty"]
        q = quotes.get(sym)
        if q is None or qty <= 0:
            continue
        meta = pos_meta[sym]
        if meta.get("is_micro") and qty * q.kraken_mid >= 250.0:
            meta["is_micro"] = False
            meta["entry"] = p.get("avg_entry") or q.kraken_mid
            meta["sl"] = float(meta["entry"]) * (1.0 - cfg.wick_stop_loss_pct)
            meta["initial_qty"] = qty
        if meta.get("is_micro"):
            if q.lead_bps <= -0.5 or (now - float(meta["entry_ts"])) >= 120.0:
                actions.append(PlannedAction("market_sell", sym, "micro_gate_exit", qty=qty))
            continue

        entry = float(meta["entry"])
        cur_bid = q.kraken_bid
        if cur_bid > float(meta["peak"]):
            meta["peak"] = cur_bid
        peak = float(meta["peak"])
        held_sec = now - float(meta["entry_ts"])

        if qty > float(meta.get("initial_qty", qty)) * 1.05:
            if p.get("avg_entry", 0.0) > 0:
                meta["entry"] = p["avg_entry"]
                sl_pct = float(meta.get("sl_pct", cfg.stop_loss_pct))
                meta["sl"] = max(float(meta["sl"]), meta["entry"] * (1.0 - sl_pct))
            meta["initial_qty"] = qty
            if open_sells.get(sym):
                for o in open_sells.get(sym, []):
                    actions.append(PlannedAction("cancel", sym, "rebalance_tp_after_add", order_id=str(o["id"])))
                continue

        if not meta.get("tp1_done") and qty < float(meta.get("initial_qty", qty)) * 0.80:
            meta["tp1_done"] = True
            meta["sl"] = max(float(meta["sl"]), entry * (1.0 + cfg.breakeven_floor_pct))

        peak_ret = (peak - entry) / entry if entry > 0 else 0.0
        # Fast breakeven lock once trade runs +0.80%
        if peak_ret >= cfg.breakeven_arm_pct:
            meta["sl"] = max(float(meta["sl"]), entry * (1.0 + cfg.breakeven_floor_pct))
        # Uncapped trailing stop once peak exceeds +1.10% (tighter when >= +1.20% equity)
        trail_dist = cfg.trail_dist_pct * (0.70 if profit_pct >= cfg.profit_lock_tight_pct else 1.0)
        if peak_ret >= cfg.trail_arm_pct:
            new_sl = max(entry * (1.0 + cfg.breakeven_floor_pct), peak * (1.0 - trail_dist))
            if new_sl > float(meta["sl"]):
                meta["sl"] = new_sl

        if cur_bid <= float(meta["sl"]):
            for o in open_sells.get(sym, []) + open_buys.get(sym, []):
                actions.append(PlannedAction("cancel", sym, "cancel_open_for_stop", order_id=str(o["id"])))
            actions.append(PlannedAction("market_sell", sym, f"stop_exit_bid_{cur_bid:.6g}", qty=qty))
            cooldowns[sym] = now + cfg.symbol_cooldown_sec
            pending_entry.pop(sym, None)
            continue

        if held_sec >= cfg.max_hold_sec:
            if q.lead_bps > 2.5 and held_sec < cfg.max_hold_sec + 600.0:
                pass
            else:
                for o in open_sells.get(sym, []) + open_buys.get(sym, []):
                    actions.append(PlannedAction("cancel", sym, "cancel_open_for_timeout", order_id=str(o["id"])))
                actions.append(PlannedAction("market_sell", sym, "time_exit", qty=qty))
                cooldowns[sym] = now + cfg.symbol_cooldown_sec
                pending_entry.pop(sym, None)
                continue

        if not meta.get("tp1_done") and not open_sells.get(sym):
            q1 = qty * cfg.tp1_share
            tp1_px = entry * (1.0 + cfg.tp1_pct)
            if q1 > 0:
                actions.append(PlannedAction("limit_sell", sym, "tp1_maker", qty=q1, limit_price=tp1_px))

    # 4. Pre-deadline entry cutoff or shock pause
    if time_to_end <= cfg.stop_new_entries_sec_before_end or now < shock_pause_until:
        reason = "pre_deadline_no_new" if time_to_end <= cfg.stop_new_entries_sec_before_end else "correlated_shock_pause"
        for sym, orders in open_buys.items():
            for o in orders:
                actions.append(PlannedAction("cancel", sym, reason, order_id=str(o["id"])))
        return actions

    # 5. Hard-gate compliance shield (final 3h45m if window_fills < target_min_fills)
    if (
        time_to_end <= cfg.gate_shield_start_sec_before_end
        and snap.window_fills < cfg.target_min_fills
        and now - float(state.get("last_micro_ts", 0.0)) >= cfg.micro_gate_interval_sec
    ):
        for gate_sym in ("BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD", "LTC-USD"):
            if gate_sym in active_syms:
                continue
            gq = quotes.get(gate_sym)
            if gq is not None and gq.spread_bps <= 4.0 and gq.lead_bps >= -2.5:
                state["last_micro_ts"] = now
                actions.append(
                    PlannedAction("market_buy", gate_sym, "min_fills_gate_shield", notional=cfg.micro_gate_notional_usd)
                )
                break

    # 6. Champion profit-lock shield: once >= +1.80% (+$1,800), stop opening new big risk!
    if profit_pct >= cfg.profit_lock_stop_new_pct:
        for sym, orders in open_buys.items():
            for o in orders:
                actions.append(PlannedAction("cancel", sym, "profit_lock_hold_lead", order_id=str(o["id"])))
        return actions

    # 7. Capacity & top-up for volume-capped entries
    real_positions = [s for s in active_syms if not pos_meta.get(s, {}).get("is_micro")]
    gross_val = sum(snap.positions[s]["qty"] * quotes[s].kraken_mid for s in real_positions if s in quotes)
    max_gross_usd = snap.equity * cfg.max_gross_frac
    if dd >= cfg.dd_half_size:
        max_gross_usd *= 0.5
    avail_gross = max(0.0, max_gross_usd - gross_val)

    if avail_gross >= 2000.0 and dd < cfg.dd_half_size:
        for sym in sorted(real_positions):
            meta = pos_meta.get(sym, {})
            q = quotes.get(sym)
            if not meta or not q or meta.get("tp1_done"):
                continue
            target_n = float(meta.get("target_notional", 0.0))
            if target_n <= 0:
                continue
            held_sec = now - float(meta.get("entry_ts", now))
            cur_val = snap.positions[sym]["qty"] * q.kraken_mid
            entry = float(meta.get("entry", q.kraken_mid))
            last_tu = float(meta.get("last_topup_ts", 0.0))
            if (
                held_sec <= cfg.topup_window_sec
                and now - last_tu >= 62.0
                and cur_val < target_n * 0.72
                and q.kraken_mid <= entry * (1.0 + cfg.topup_max_chase_pct)
                and q.kraken_mid >= entry * 0.994
                and q.lead_bps >= -0.5
            ):
                add_n = min(target_n - cur_val, avail_gross, snap.cash * 0.92)
                if add_n >= 2000.0:
                    meta["last_topup_ts"] = now
                    actions.append(PlannedAction("market_buy", sym, "volcap_entry_topup", notional=add_n))
                    avail_gross -= add_n

    # 8. Engine A (Active Uptrend Leader Riding) & Engine B (Active Dip Reversal)
    # Time-aware urgency boost in final 4h if still behind Top-3 target (< +0.45%)
    urgent = (time_to_end <= cfg.urgent_window_sec) and (profit_pct < cfg.urgent_profit_floor)
    tr_btc_1h = cfg.trend_btc_1h_min * (0.50 if urgent else 1.0)
    tr_btc_4h = cfg.trend_btc_4h_min * (0.50 if urgent else 1.0)
    tr_sym_1h = cfg.trend_sym_1h_min * (0.50 if urgent else 1.0)
    dip_dd_min = cfg.dip_dd_3h_min * (0.72 if urgent else 1.0)
    big3 = ("BTC-USD", "ETH-USD", "SOL-USD")

    btc_bar = bars.get("BTC-USD")
    if (
        len(real_positions) < cfg.max_positions
        and avail_gross >= snap.equity * 0.06
        and dd < cfg.dd_half_size
        and btc_bar is not None
    ):
        # Engine A: Uptrend leader riding (Big-3 deep liquidity prioritized so 95% capital deploys cleanly!)
        if (
            btc_bar.ema_1h_5m > 0
            and btc_bar.prev_5m_close > btc_bar.ema_1h_5m
            and btc_bar.ret_1h >= tr_btc_1h
            and btc_bar.ret_4h >= tr_btc_4h
            and btc_bar.ret_15m > cfg.trend_btc_15m_min
        ):
            trend_cands: list[tuple[float, str]] = []
            for sym, st in bars.items():
                if sym in active_syms or sym in real_positions or now < float(cooldowns.get(sym, 0.0)):
                    continue
                if st.last_5m_bar_ms > 0 and bar_acted.get(sym) == st.last_5m_bar_ms:
                    continue
                q = quotes.get(sym)
                if q is None or q.spread_bps > 5.0 or q.lead_bps < -1.5:
                    continue
                green_body = st.prev_5m_close > st.bar_open_5m if st.bar_open_5m > 0 else st.last_5m_green
                if (
                    st.ema_1h_5m > 0
                    and st.ema_3h_5m > 0
                    and st.prev_5m_close > st.ema_1h_5m
                    and st.ema_1h_5m > st.ema_3h_5m
                    and st.prev_5m_close <= st.ema_3h_5m * (1.0 + cfg.trend_max_ext_ema3h)
                    and st.ret_1h >= tr_sym_1h
                    and st.ret_15m <= cfg.trend_sym_15m_max
                    and st.tbi_5m >= cfg.trend_tbi_min
                    and green_body
                ):
                    liq_bonus = 0.012 if sym in big3 else 0.0
                    score = liq_bonus + st.ret_1h + st.tbi_5m * 0.01 + max(0.0, q.lead_bps) * 0.0004
                    trend_cands.append((score, sym))
            trend_cands.sort(reverse=True)
            for _, best_sym in trend_cands[: max(0, cfg.max_positions - len(real_positions))]:
                notional = min(
                    compute_position_notional(snap.equity, bars.get(best_sym), cfg, dd, base_frac=cfg.active_sym_frac),
                    avail_gross,
                    snap.cash * 0.94,
                )
                if notional < snap.equity * 0.05:
                    break
                for o in open_buys.get(best_sym, []):
                    actions.append(PlannedAction("cancel", best_sym, "replace_bid_with_trend", order_id=str(o["id"])))
                pending_entry[best_sym] = {"sl_pct": cfg.stop_loss_pct, "target_notional": notional, "ts": now}
                if bars[best_sym].last_5m_bar_ms > 0:
                    bar_acted[best_sym] = bars[best_sym].last_5m_bar_ms
                actions.append(PlannedAction("market_buy", best_sym, "trend_follow_leader", notional=notional))
                avail_gross -= notional
                real_positions.append(best_sym)

        # Engine B: Active Oversold Dip Reversal (Big-3 prioritized, up to remaining slots)
        if (
            len(real_positions) < cfg.max_positions
            and avail_gross >= snap.equity * 0.06
            and btc_bar.ret_15m > cfg.dip_btc_min_15m
        ):
            dip_cands: list[tuple[float, str]] = []
            for sym, st in bars.items():
                if sym in active_syms or sym in real_positions or now < float(cooldowns.get(sym, 0.0)):
                    continue
                if st.last_5m_bar_ms > 0 and bar_acted.get(sym) == st.last_5m_bar_ms:
                    continue
                q = quotes.get(sym)
                if q is None or q.spread_bps > 5.0 or q.lead_bps < -1.5:
                    continue
                if (
                    st.dd_3h_hi <= -dip_dd_min
                    and st.min_rsi3_5m <= cfg.dip_rsi_max
                    and st.last_5m_green
                    and st.tbi_5m >= cfg.dip_tbi_min
                ):
                    liq_bonus = 0.012 if sym in big3 else 0.0
                    score = liq_bonus + (-st.dd_3h_hi) + st.tbi_5m * 0.02
                    dip_cands.append((score, sym))
            dip_cands.sort(reverse=True)
            for _, best_sym in dip_cands[: max(0, cfg.max_positions - len(real_positions))]:
                notional = min(
                    compute_position_notional(snap.equity, bars.get(best_sym), cfg, dd, base_frac=cfg.active_sym_frac),
                    avail_gross,
                    snap.cash * 0.94,
                )
                if notional < snap.equity * 0.05:
                    break
                for o in open_buys.get(best_sym, []):
                    actions.append(PlannedAction("cancel", best_sym, "replace_bid_with_dip", order_id=str(o["id"])))
                pending_entry[best_sym] = {"sl_pct": cfg.stop_loss_pct, "target_notional": notional, "ts": now}
                if bars[best_sym].last_5m_bar_ms > 0:
                    bar_acted[best_sym] = bars[best_sym].last_5m_bar_ms
                actions.append(PlannedAction("market_buy", best_sym, "active_dip_reversal", notional=notional))
                avail_gross -= notional
                real_positions.append(best_sym)

    # 9. Engine C: Passive Flash-Wick Resting Bids on remaining slots (<= 24% per order)
    if len(real_positions) >= cfg.max_positions or avail_gross < snap.equity * 0.06:
        for sym, orders in open_buys.items():
            for o in orders:
                actions.append(PlannedAction("cancel", sym, "at_capacity_clear_bids", order_id=str(o["id"])))
        return actions

    bp_budget = min(
        max(0.0, snap.buying_power - cfg.buying_power_reserve_usd),
        snap.equity * cfg.max_resting_notional_frac,
    )
    reserved_notional = 0.0
    bid_meta: dict[str, dict[str, Any]] = state.setdefault("resting_bids", {})

    eligible: list[tuple[float, str, float]] = []
    for sym, q in quotes.items():
        if sym in active_syms or sym in real_positions or now < float(cooldowns.get(sym, 0.0)):
            continue
        spread_limit = cfg.max_entry_spread_bps * (1.5 if sym in open_buys else 1.0)
        if q.spread_bps > spread_limit:
            continue
        st = bars.get(sym)
        atr_pct = st.atr_5m_pct if st is not None else 0.0034
        prio = 1.0 if sym in ("BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD") else 0.85
        hold_bonus = 0.08 if sym in open_buys else 0.0
        score = prio + hold_bonus + min(atr_pct * 100.0, 1.2) - q.spread_bps * 0.04
        if q.funding_bps < -0.5:
            score += 0.15
        drop = compute_wick_drop(st, q, cfg)
        eligible.append((score, sym, drop))

    eligible.sort(reverse=True)
    target_syms = {sym: drop for _, sym, drop in eligible[: cfg.max_resting_bids]}

    for sym, orders in open_buys.items():
        if sym not in target_syms:
            for o in orders:
                actions.append(PlannedAction("cancel", sym, "symbol_not_in_bid_set", order_id=str(o["id"])))

    for _, sym, drop in eligible[: cfg.max_resting_bids]:
        q = quotes[sym]
        target_px = q.kraken_mid * (1.0 - drop)
        notional = min(
            compute_position_notional(snap.equity, bars.get(sym), cfg, dd),
            snap.equity * cfg.max_single_order_frac,
            avail_gross,
            snap.cash * 0.94,
        )
        if notional < snap.equity * 0.05 or reserved_notional + notional > bp_budget:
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
