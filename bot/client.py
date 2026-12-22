"""Hardened REST client and decimal quantization utilities for predicted.gg."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ASSET_CLASS_CRYPTO = "crypto"
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$")
TAGGED_ID_RE = re.compile(r"^mf1\.([0-9a-f]{8})\.([0-9]+)$")


class OrderRefusedError(RuntimeError):
    """Structured venue refusal (e.g. HTTP 422 volume_cap) carrying details."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}

    @property
    def reason(self) -> str:
        return str(self.details.get("reason", ""))

    @property
    def max_qty(self) -> float | None:
        raw = self.details.get("max_qty")
        if raw is None:
            return None
        try:
            val = float(raw)
            return val if val > 0 else None
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    status: str
    tradable: bool
    min_qty: Decimal
    qty_increment: Decimal
    price_increment: Decimal


def to_decimal(val: Any, default: str = "0") -> Decimal:
    if val is None or val == "":
        return Decimal(default)
    return Decimal(str(val))


def format_decimal(val: Decimal) -> str:
    norm = val.normalize()
    text = format(norm, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if text and text != "-0" else "0"


def quantize_qty(qty: float, spec: InstrumentSpec) -> str | None:
    d_qty = Decimal(str(qty))
    if d_qty <= 0 or spec.qty_increment <= 0:
        return None
    steps = (d_qty / spec.qty_increment).to_integral_value(rounding=ROUND_DOWN)
    q = steps * spec.qty_increment
    if q < spec.min_qty:
        return None
    return format_decimal(q)


def quantize_price(price: float, spec: InstrumentSpec, round_down: bool = True) -> str | None:
    d_px = Decimal(str(price))
    if d_px <= 0 or spec.price_increment <= 0:
        return None
    rounding = ROUND_DOWN if round_down else ROUND_HALF_UP
    steps = (d_px / spec.price_increment).to_integral_value(rounding=rounding)
    p = steps * spec.price_increment
    if p <= 0:
        return None
    return format_decimal(p)


class SequenceStore:
    """Crash-safe monotonic order sequence store persisted outside the git repo."""

    def __init__(self, state_path: Path, commit8: str) -> None:
        if not COMMIT8_RE.match(commit8):
            raise ValueError("commit8 must be exactly 8 lowercase hex characters")
        self.state_path = state_path
        self.commit8 = commit8
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
            except (OSError, json.JSONDecodeError):
                pass
        return {"seq": 0, "positions": {}, "cooldowns": {}, "shock_fills": [], "peak_equity": 100000.0}

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)

    @property
    def data(self) -> dict[str, Any]:
        return self._data

    def sync_seq_floor(self, min_seq: int) -> None:
        cur = int(self._data.get("seq", 0))
        if min_seq > cur:
            self._data["seq"] = int(min_seq)
            self.save()

    def next_client_order_id(self) -> str:
        nxt = int(self._data.get("seq", 0)) + 1
        self._data["seq"] = nxt
        self.save()
        return f"mf1.{self.commit8}.{nxt}"


class PredictedClient:
    """Minimal stdlib HTTP client for api.predicted.gg with retry and strict crypto gating."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        retries: int = 4,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urlencode({k: v for k, v in params.items() if v is not None})}"
        raw_body = None if payload is None else json.dumps(payload).encode("utf-8")

        for attempt in range(retries):
            req = Request(
                url,
                data=raw_body,
                method=method,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                    "User-Agent": "pc-race-02/1.0",
                },
            )
            try:
                with urlopen(req, timeout=self.timeout) as resp:
                    text = resp.read().decode("utf-8")
                    return json.loads(text) if text else {}
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 422:
                    try:
                        err_doc = json.loads(body)
                        if isinstance(err_doc, dict) and err_doc.get("code") == "order_refused":
                            raise OrderRefusedError(
                                str(err_doc.get("code", "order_refused")),
                                str(err_doc.get("message", body[:300])),
                                err_doc.get("details") if isinstance(err_doc.get("details"), dict) else {},
                            ) from exc
                    except (json.JSONDecodeError, ValueError):
                        pass
                if exc.code == 429 and attempt + 1 < retries:
                    retry_after = float(exc.headers.get("Retry-After", "2") or "2")
                    time.sleep(min(30.0, max(1.0, retry_after)))
                    continue
                if exc.code in (500, 502, 503, 504) and attempt + 1 < retries:
                    time.sleep(min(10.0, 1.0 * (2**attempt)))
                    continue
                raise RuntimeError(f"HTTP {exc.code} {method} {path}: {body[:400]}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                if attempt + 1 < retries:
                    time.sleep(min(10.0, 1.0 * (2**attempt)))
                    continue
                raise RuntimeError(f"Network error {method} {path}: {exc}") from exc
        raise RuntimeError(f"Exhausted retries for {method} {path}")

    def get_account(self) -> dict[str, Any]:
        return self._request("GET", "/v1/account")

    def get_positions(self) -> list[dict[str, Any]]:
        doc = self._request("GET", "/v1/positions")
        return list(doc.get("items", []))

    def get_orders(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        doc = self._request("GET", "/v1/orders", params=params)
        return list(doc.get("items", []))

    def get_order(self, order_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/orders/{order_id}")

    def get_crypto_instruments(self) -> dict[str, InstrumentSpec]:
        doc = self._request("GET", "/v1/instruments", params={"asset_class": ASSET_CLASS_CRYPTO, "limit": 500})
        specs: dict[str, InstrumentSpec] = {}
        for item in doc.get("items", []):
            if item.get("asset_class") != ASSET_CLASS_CRYPTO:
                continue
            sym = str(item["symbol"])
            specs[sym] = InstrumentSpec(
                symbol=sym,
                status=str(item.get("status", "")),
                tradable=bool(item.get("tradable", False)),
                min_qty=to_decimal(item.get("min_qty"), "0"),
                qty_increment=to_decimal(item.get("qty_increment"), "0.00000001"),
                price_increment=to_decimal(item.get("price_increment"), "0.01"),
            )
        return specs

    def get_window(self, handle: str, start_iso: str, end_iso: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/v1/agents/{handle}/window",
            params={"from": start_iso, "to": end_iso, "class": ASSET_CLASS_CRYPTO},
        )

    def place_crypto_order(self, order_req: dict[str, Any]) -> dict[str, Any]:
        if order_req.get("asset_class") != ASSET_CLASS_CRYPTO:
            raise ValueError("Refusing non-crypto order")
        cid = str(order_req.get("client_order_id", ""))
        if not TAGGED_ID_RE.match(cid):
            raise ValueError(f"Refusing untagged client_order_id: {cid!r}")
        return self._request("POST", "/v1/orders", payload=order_req)

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/v1/orders/{order_id}")

    def reconcile_max_seq(self, commit8: str) -> int:
        max_seq = 0
        try:
            orders = self.get_orders(limit=500)
        except Exception:
            return 0
        for item in orders:
            cid = str(item.get("client_order_id", ""))
            m = TAGGED_ID_RE.match(cid)
            if m and m.group(1) == commit8:
                max_seq = max(max_seq, int(m.group(2)))
        return max_seq
