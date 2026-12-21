"""Deterministic bind-by-receipt helper for predicted-crypto-race-02."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def build_bind_nonce(slug: str, account_id: str, agent_id: str) -> str:
    payload = f"makefun predicted bind v1\n{slug}\n{account_id}\n{agent_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    b32 = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    return f"mf1:{b32[:40]}"


def post_order(base_url: str, api_key: str, body: dict[str, Any]) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/orders"
    req = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "pc-race-02/1.0",
        },
    )
    try:
        with urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST /v1/orders failed ({exc.code}): {detail[:400]}") from exc


def main() -> int:
    base_url = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or "https://api.predicted.gg"
    )
    api_key = os.environ.get("CT_API_KEY", "").strip()
    account_id = os.environ.get("MAKEFUN_ACCOUNT_ID", "").strip()
    agent_id = os.environ.get("PREDICTED_AGENT_ID", "").strip()
    handle = os.environ.get("PREDICTED_AGENT_HANDLE", "").strip()
    slug = os.environ.get("COMPETITION_SLUG", "predicted-crypto-race-02").strip()
    out_path = Path(os.environ.get("PREDICTED_OUT", "PREDICTED.json")).resolve()

    missing = [
        k for k, v in (
            ("CT_API_KEY", api_key),
            ("MAKEFUN_ACCOUNT_ID", account_id),
            ("PREDICTED_AGENT_ID", agent_id),
            ("PREDICTED_AGENT_HANDLE", handle),
        )
        if not v
    ]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    nonce = build_bind_nonce(slug, account_id, agent_id)
    order_req = {
        "client_order_id": nonce,
        "symbol": "BTC-USD",
        "asset_class": "crypto",
        "side": "buy",
        "type": "limit",
        "qty": "0.0001",
        "limit_price": "1",
        "time_in_force": "gtc",
    }
    resp = post_order(base_url, api_key, order_req)
    order = resp.get("order")
    receipt = resp.get("receipt")
    if not isinstance(order, dict) or not isinstance(receipt, dict):
        raise RuntimeError("Unexpected response shape from POST /v1/orders")

    record = {"handle": handle, "order": order, "receipt": receipt}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Bound @{handle} with nonce={nonce} order_id={receipt.get('order_id')} -> {out_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as err:
        print(f"Bind error: {err}", file=sys.stderr)
        raise SystemExit(1)
