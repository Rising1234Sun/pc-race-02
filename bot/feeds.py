"""Multi-venue real-time market data and microstructure snapshot loader."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import time
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

# 6 deepest-liquidity spot majors on Kraken/Binance for reliable volume_cap execution
UNIVERSE_CONFIG: list[tuple[str, str, str, str | None]] = [
    ("BTC-USD", "XXBTZUSD", "BTCUSDT", "BTC-USD"),
    ("ETH-USD", "XETHZUSD", "ETHUSDT", "ETH-USD"),
    ("SOL-USD", "SOLUSD", "SOLUSDT", "SOL-USD"),
    ("XRP-USD", "XXRPZUSD", "XRPUSDT", "XRP-USD"),
    ("LTC-USD", "XLTCZUSD", "LTCUSDT", "LTC-USD"),
    ("DOGE-USD", "XDGUSD", "DOGEUSDT", "DOGE-USD"),
]


@dataclass
class QuoteSnap:
    symbol: str
    kraken_bid: float
    kraken_ask: float
    kraken_mid: float
    kraken_bid_usd: float
    kraken_ask_usd: float
    spread_bps: float
    binance_mid: float | None = None
    coinbase_mid: float | None = None
    lead_bps: float = 0.0
    funding_bps: float = 0.0
    perp_basis_bps: float = 0.0


@dataclass
class BarStats:
    symbol: str
    last_close: float
    atr_5m_pct: float
    ret_15m: float
    ret_1h: float
    ret_4h: float
    ret_24h: float
    vol_ratio_15m: float
    tbi_15m: float
    last_bar_green: bool
    reclaim_1h_high: bool
    above_ema6h: bool
    above_ema24h: bool
    prev_5m_close: float
    updated_ts: float
    # 5m closed-bar tactical reversal & breakout features
    dd_3h_hi: float = 0.0
    prev_high_2_5h: float = 0.0
    rsi_14_5m: float = 50.0
    min_rsi3_5m: float = 50.0
    last_5m_green: bool = False
    prev_5m_red: bool = False
    reclaim_prev_mid: bool = False
    higher_low_5m: bool = False
    swing_low_3bar: float = 0.0
    vol_ratio_5m: float = 1.0
    tbi_5m: float = 0.0
    last_5m_bar_ms: int = 0


def _http_json(url: str, timeout: float = 8.0) -> Any:
    urls = [url]
    if url.startswith("https://api.binance.com/"):
        urls.append(url.replace("https://api.binance.com/", "https://data-api.binance.vision/", 1))
    last_exc: Exception | None = None
    for attempt in range(2):
        for target in urls:
            try:
                req = Request(target, headers={"User-Agent": "pc-race-02/1.0", "Accept": "application/json"})
                with urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_exc = exc
        time.sleep(0.35)
    raise last_exc if last_exc is not None else RuntimeError(f"request failed: {url}")


def _ema_series(xs: list[float], span: int) -> list[float]:
    if not xs:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [xs[0]]
    for x in xs[1:]:
        out.append(alpha * x + (1.0 - alpha) * out[-1])
    return out


def _ema(xs: list[float], span: int) -> float:
    s = _ema_series(xs, span)
    return s[-1] if s else 0.0


class MarketFeed:
    """Combines Kraken spot quotes with Binance/Coinbase fair value and kline features."""

    def __init__(self, symbols: list[str] | None = None) -> None:
        wanted = set(symbols) if symbols else {row[0] for row in UNIVERSE_CONFIG}
        self.universe = [row for row in UNIVERSE_CONFIG if row[0] in wanted]
        self.basis_ema: dict[str, float] = {}
        self.funding_cache: dict[str, tuple[float, float]] = {}
        self.funding_ts: float = 0.0
        self.bar_cache: dict[str, BarStats] = {}
        self.bars_ts: float = 0.0

    def _fetch_kraken_tickers(self) -> dict[str, dict[str, Any]]:
        pairs = ",".join(row[1] for row in self.universe)
        doc = _http_json(f"https://api.kraken.com/0/public/Ticker?pair={pairs}", timeout=8.0)
        return dict(doc.get("result", {}))

    def _fetch_binance_books(self) -> dict[str, tuple[float, float]]:
        bsyms = json.dumps([row[2] for row in self.universe], separators=(",", ":"))
        url = f"https://api.binance.com/api/v3/ticker/bookTicker?symbols={quote(bsyms)}"
        rows = _http_json(url, timeout=8.0)
        out: dict[str, tuple[float, float]] = {}
        for item in rows:
            out[str(item["symbol"])] = (float(item["bidPrice"]), float(item["askPrice"]))
        return out

    def _fetch_coinbase_majors(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for sym in ("BTC-USD", "ETH-USD", "SOL-USD"):
            try:
                doc = _http_json(f"https://api.exchange.coinbase.com/products/{sym}/ticker", timeout=5.0)
                bid = float(doc.get("bid", 0.0))
                ask = float(doc.get("ask", 0.0))
                if bid > 0 and ask > 0:
                    out[sym] = 0.5 * (bid + ask)
            except Exception:
                pass
        return out

    def refresh_funding_if_stale(self, max_age_sec: float = 180.0) -> None:
        now = time.time()
        if now - self.funding_ts < max_age_sec and self.funding_cache:
            return
        try:
            rows = _http_json("https://fapi.binance.com/fapi/v1/premiumIndex", timeout=8.0)
            pmap = {str(x["symbol"]): x for x in rows}
            for sym, _, bsym, _ in self.universe:
                if bsym in pmap:
                    item = pmap[bsym]
                    fr_bps = float(item.get("lastFundingRate", 0.0)) * 10000.0
                    mp = float(item.get("markPrice", 0.0))
                    ip = float(item.get("indexPrice", 0.0))
                    basis = ((mp / ip) - 1.0) * 10000.0 if ip > 0 else 0.0
                    self.funding_cache[sym] = (fr_bps, basis)
            self.funding_ts = now
        except Exception:
            pass

    def fetch_quotes(self) -> dict[str, QuoteSnap]:
        self.refresh_funding_if_stale()
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_kr = pool.submit(self._fetch_kraken_tickers)
            f_bn = pool.submit(self._fetch_binance_books)
            f_cb = pool.submit(self._fetch_coinbase_majors)
            kraken = f_kr.result()
            try:
                binance = f_bn.result()
            except Exception:
                binance = {}
            try:
                coinbase = f_cb.result()
            except Exception:
                coinbase = {}

        out: dict[str, QuoteSnap] = {}
        for sym, kpair, bsym, _ in self.universe:
            tk = kraken.get(kpair)
            if not tk:
                continue
            ask = float(tk["a"][0])
            ask_lot = float(tk["a"][2])
            bid = float(tk["b"][0])
            bid_lot = float(tk["b"][2])
            if bid <= 0 or ask <= 0:
                continue
            mid = 0.5 * (bid + ask)
            spr_bps = (ask - bid) / mid * 10000.0

            b_mid: float | None = None
            lead_bps = 0.0
            if bsym in binance:
                bb, ba = binance[bsym]
                if bb > 0 and ba > 0:
                    b_mid = 0.5 * (bb + ba)
                    raw_diff = math.log(b_mid / mid) * 10000.0
                    prev_basis = self.basis_ema.get(sym)
                    if prev_basis is None:
                        self.basis_ema[sym] = raw_diff
                    else:
                        lead_bps = raw_diff - prev_basis
                        self.basis_ema[sym] = 0.04 * raw_diff + 0.96 * prev_basis

            cb_mid = coinbase.get(sym)
            if cb_mid is not None and cb_mid > 0:
                cb_lead = math.log(cb_mid / mid) * 10000.0
                lead_bps = 0.6 * lead_bps + 0.4 * cb_lead if b_mid is not None else cb_lead

            fr_bps, p_basis = self.funding_cache.get(sym, (0.0, 0.0))
            out[sym] = QuoteSnap(
                symbol=sym,
                kraken_bid=bid,
                kraken_ask=ask,
                kraken_mid=mid,
                kraken_bid_usd=bid * bid_lot,
                kraken_ask_usd=ask * ask_lot,
                spread_bps=spr_bps,
                binance_mid=b_mid,
                coinbase_mid=cb_mid,
                lead_bps=lead_bps,
                funding_bps=fr_bps,
                perp_basis_bps=p_basis,
            )
        return out

    def _fetch_symbol_bars(self, sym: str, bsym: str) -> BarStats | None:
        kl5 = _http_json(f"https://api.binance.com/api/v3/klines?symbol={bsym}&interval=5m&limit=64", timeout=8.0)
        kl15 = _http_json(f"https://api.binance.com/api/v3/klines?symbol={bsym}&interval=15m&limit=104", timeout=8.0)
        if len(kl5) < 42 or len(kl15) < 98:
            return None

        # Completed 5m bars (exclude the still-forming final candle)
        bars5 = kl5[:-1]
        o5 = [float(r[1]) for r in bars5]
        h5 = [float(r[2]) for r in bars5]
        l5 = [float(r[3]) for r in bars5]
        c5 = [float(r[4]) for r in bars5]
        qv5 = [float(r[7]) for r in bars5]
        tb5 = [float(r[10]) for r in bars5]
        last_5m_ms = int(bars5[-1][0])

        trs5 = [h5[0] - l5[0]] + [
            max(h5[i] - l5[i], abs(h5[i] - c5[i - 1]), abs(l5[i] - c5[i - 1]))
            for i in range(1, len(c5))
        ]
        atr5 = _ema(trs5, 20)
        atr_5m_pct = atr5 / c5[-1] if c5[-1] > 0 else 0.004

        # 5m RSI(14) series
        gains5 = [0.0] + [max(0.0, c5[i] - c5[i - 1]) for i in range(1, len(c5))]
        losses5 = [0.0] + [max(0.0, c5[i - 1] - c5[i]) for i in range(1, len(c5))]
        ag5 = _ema_series(gains5, 14)
        al5 = _ema_series(losses5, 14)
        rsi5 = [100.0 - 100.0 / (1.0 + ag5[i] / max(al5[i], 1e-12)) for i in range(len(c5))]

        vavg5 = _ema(qv5, 20)
        vol_ratio_5m = qv5[-1] / max(vavg5, 1e-9)
        q2 = sum(qv5[-2:])
        b2 = sum(tb5[-2:])
        tbi_5m = (2.0 * b2 / q2 - 1.0) if q2 > 0 else 0.0

        hi_3h = max(h5[-36:])
        dd_3h_hi = (c5[-1] / hi_3h - 1.0) if hi_3h > 0 else 0.0
        prev_high_2_5h = max(h5[-31:-1])
        last_5m_green = c5[-1] > o5[-1] and c5[-1] > c5[-2]
        prev_5m_red = c5[-2] < o5[-2]
        reclaim_prev_mid = c5[-1] > 0.5 * (o5[-2] + c5[-2])
        higher_low_5m = l5[-1] >= l5[-2] * 0.9985
        swing_low_3bar = min(l5[-3:])

        ret_15m = c5[-1] / c5[-4] - 1.0
        ret_1h = c5[-1] / c5[-13] - 1.0

        # Completed 15m bars for higher-timeframe context
        o15 = [float(r[1]) for r in kl15[:-1]]
        h15 = [float(r[2]) for r in kl15[:-1]]
        c15 = [float(r[4]) for r in kl15[:-1]]
        qv15 = [float(r[7]) for r in kl15[:-1]]
        tb15 = [float(r[10]) for r in kl15[:-1]]

        last_c = c15[-1]
        ret_4h = last_c / c15[-17] - 1.0
        ret_24h = last_c / c15[-97] - 1.0
        avg_qv = sum(qv15[-33:-1]) / 32.0
        vol_ratio = max(qv15[-1], qv15[-2]) / avg_qv if avg_qv > 0 else 1.0
        tbi = (2.0 * tb15[-1] / qv15[-1] - 1.0) if qv15[-1] > 0 else 0.0
        last_green = last_c > o15[-1] and last_c > c15[-2]
        reclaim_1h = last_c > max(h15[-5:-1])
        ema6h = _ema(c15, 24)
        ema24h = _ema(c15, 96)

        return BarStats(
            symbol=sym,
            last_close=last_c,
            atr_5m_pct=atr_5m_pct,
            ret_15m=ret_15m,
            ret_1h=ret_1h,
            ret_4h=ret_4h,
            ret_24h=ret_24h,
            vol_ratio_15m=vol_ratio,
            tbi_15m=tbi,
            last_bar_green=last_green,
            reclaim_1h_high=reclaim_1h,
            above_ema6h=last_c > ema6h,
            above_ema24h=last_c > ema24h,
            prev_5m_close=c5[-1],
            updated_ts=time.time(),
            dd_3h_hi=dd_3h_hi,
            prev_high_2_5h=prev_high_2_5h,
            rsi_14_5m=rsi5[-1],
            min_rsi3_5m=min(rsi5[-3:]),
            last_5m_green=last_5m_green,
            prev_5m_red=prev_5m_red,
            reclaim_prev_mid=reclaim_prev_mid,
            higher_low_5m=higher_low_5m,
            swing_low_3bar=swing_low_3bar,
            vol_ratio_5m=vol_ratio_5m,
            tbi_5m=tbi_5m,
            last_5m_bar_ms=last_5m_ms,
        )

    def refresh_bars_if_stale(self, max_age_sec: float = 45.0) -> dict[str, BarStats]:
        now = time.time()
        if now - self.bars_ts < max_age_sec and len(self.bar_cache) >= len(self.universe):
            return self.bar_cache
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(self._fetch_symbol_bars, sym, bsym): sym for sym, _, bsym, _ in self.universe}
            for fut, sym in futures.items():
                try:
                    stats = fut.result()
                    if stats is not None:
                        self.bar_cache[sym] = stats
                except Exception:
                    pass
        if self.bar_cache:
            self.bars_ts = now
        return self.bar_cache
