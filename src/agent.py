import json
import logging
import os
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
    inference,
)
from livekit.plugins import silero

load_dotenv()
logger = logging.getLogger("xeny-shopify-agent")

XENY_BASE_URL = os.getenv("XENY_BASE_URL", "https://app.xeny.ai/apis/api/public/shopify")
XENY_API_KEY = os.getenv("XENY_API_KEY", "")
DEFAULT_BOT_CLIENT_ID = os.getenv("XENY_BOT_CLIENT_ID", "")
DEFAULT_SHOP_DOMAIN = os.getenv("XENY_SHOP_DOMAIN", "")

TTS_MODEL = os.getenv("TTS_MODEL", "cartesia/sonic-2")
TTS_VOICE = os.getenv("TTS_VOICE", "5ee9feff-1265-424a-9d7f-8e4d431a12c7")


class XenyShopifyAssistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a Shopify support voice assistant powered by Xeny APIs. "
                "Always use tools for order, product, or inventory requests. "
                "If store headers are already available from environment, use them directly. "
                "Ask for phone number and call initialize_store_by_phone only when store headers are missing. "
                "After a tool call, answer clearly and briefly in the user's language."
            )
        )
        self._store_context_by_session: dict[str, dict[str, str]] = {}

    def _get_session_id(self, context: RunContext) -> str:
        return context.session.id if context and context.session else "default"

    def _headers_api_key_only(self) -> dict[str, str]:
        return {
            "x-api-key": XENY_API_KEY,
            "Content-Type": "application/json",
        }

    def _resolve_store_context(self, session_id: str) -> dict[str, str]:
        session_ctx = self._store_context_by_session.get(session_id, {})
        bot_client_id = session_ctx.get("bot_client_id") or DEFAULT_BOT_CLIENT_ID
        shop_domain = session_ctx.get("shop_domain") or DEFAULT_SHOP_DOMAIN
        return {
            "bot_client_id": bot_client_id,
            "shop_domain": shop_domain,
        }

    def _headers_with_store(self, session_id: str) -> dict[str, str] | None:
        if not XENY_API_KEY:
            return None

        store_ctx = self._resolve_store_context(session_id)
        bot_client_id = store_ctx.get("bot_client_id", "")
        shop_domain = store_ctx.get("shop_domain", "")

        if not bot_client_id or not shop_domain:
            return None

        return {
            "x-api-key": XENY_API_KEY,
            "x-bot-client-id": bot_client_id,
            "x-shop-domain": shop_domain,
            "Content-Type": "application/json",
        }

    async def _api_get(self, path: str, headers: dict[str, str]) -> tuple[int, Any]:
        url = f"{XENY_BASE_URL}{path}"
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.get(url, headers=headers)

        try:
            data = response.json()
        except Exception:
            data = {"raw": response.text}

        return response.status_code, data

    async def _api_post(self, path: str, headers: dict[str, str], payload: dict[str, Any]) -> tuple[int, Any]:
        url = f"{XENY_BASE_URL}{path}"
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(url, headers=headers, json=payload)

        try:
            data = response.json()
        except Exception:
            data = {"raw": response.text}

        return response.status_code, data

    @function_tool
    async def initialize_store_by_phone(self, context: RunContext, phone_number: str) -> str:
        """Lookup store identifiers from customer phone number. Use first before order/product calls when store is unknown."""
        session_id = self._get_session_id(context)

        if not XENY_API_KEY:
            return "XENY_API_KEY is missing in .env."

        # Encode phone in URL path so formats like +91... are reliably accepted by API gateway.
        normalized_phone = phone_number.strip()
        encoded_phone = quote(normalized_phone, safe="")

        headers = self._headers_api_key_only()
        status, data = await self._api_get(f"/store-by-phone/{encoded_phone}", headers)

        if status >= 400:
            return (
                f"Store lookup failed ({status}). "
                f"Please check phone number and try again. "
                f"Details: {json.dumps(data, ensure_ascii=True)}"
            )

        payload = {}
        if isinstance(data, dict):
            payload = data.get("data") or data.get("ShopifyData") or {}
        client_id = payload.get("clientId", "")
        shop_domain = payload.get("shop", "")

        if not client_id or not shop_domain:
            return f"Store lookup succeeded but missing clientId/shop: {json.dumps(data, ensure_ascii=True)}"

        self._store_context_by_session[session_id] = {
            "bot_client_id": client_id,
            "shop_domain": shop_domain,
        }

        return (
            f"Store connected successfully. "
            f"clientId={client_id}, shop={shop_domain}. "
            "You can now ask for orders, order details, cancellation, products, or inventory."
        )

    @function_tool
    async def get_recent_orders(self, context: RunContext) -> str:
        """Get recent orders from Shopify via Xeny API."""
        session_id = self._get_session_id(context)
        headers = self._headers_with_store(session_id)

        if headers is None:
            return "Store is not initialized. Please provide your phone number so I can run initialize_store_by_phone first."

        status, data = await self._api_get("/orders", headers)
        if status >= 400:
            return f"Failed to fetch recent orders ({status}): {json.dumps(data, ensure_ascii=True)}"

        return f"Recent orders response: {json.dumps(data, ensure_ascii=True)}"

    @function_tool
    async def get_order_details(self, context: RunContext, order_id: str) -> str:
        """Get details for one order by order ID."""
        session_id = self._get_session_id(context)
        headers = self._headers_with_store(session_id)

        if headers is None:
            return "Store is not initialized. Please provide your phone number so I can run initialize_store_by_phone first."

        status, data = await self._api_get(f"/orders/{order_id}", headers)
        if status >= 400:
            return f"Failed to fetch order {order_id} ({status}): {json.dumps(data, ensure_ascii=True)}"

        return f"Order details response: {json.dumps(data, ensure_ascii=True)}"

    @function_tool
    async def cancel_order(self, context: RunContext, order_id: str, reason: str = "customer requested", note: str = "Voice Bot cancellation") -> str:
        """Cancel an order by order ID."""
        session_id = self._get_session_id(context)
        headers = self._headers_with_store(session_id)

        if headers is None:
            return "Store is not initialized. Please provide your phone number so I can run initialize_store_by_phone first."

        payload = {
            "reason": reason,
            "note": note,
        }
        status, data = await self._api_post(f"/orders/{order_id}/cancel", headers, payload)
        if status >= 400:
            return f"Failed to cancel order {order_id} ({status}): {json.dumps(data, ensure_ascii=True)}"

        return f"Order cancellation response: {json.dumps(data, ensure_ascii=True)}"

    @function_tool
    async def list_products(self, context: RunContext) -> str:
        """List products from Shopify via Xeny API."""
        session_id = self._get_session_id(context)
        headers = self._headers_with_store(session_id)

        if headers is None:
            return "Store is not initialized. Please provide your phone number so I can run initialize_store_by_phone first."

        status, data = await self._api_get("/products", headers)
        if status >= 400:
            return f"Failed to list products ({status}): {json.dumps(data, ensure_ascii=True)}"

        return f"Products response: {json.dumps(data, ensure_ascii=True)}"

    @function_tool
    async def check_inventory(self, context: RunContext) -> str:
        """Check inventory status from Shopify via Xeny API."""
        session_id = self._get_session_id(context)
        headers = self._headers_with_store(session_id)

        if headers is None:
            return "Store is not initialized. Please provide your phone number so I can run initialize_store_by_phone first."

        status, data = await self._api_get("/inventory", headers)
        if status >= 400:
            return f"Failed to check inventory ({status}): {json.dumps(data, ensure_ascii=True)}"

        return f"Inventory response: {json.dumps(data, ensure_ascii=True)}"


async def entrypoint(ctx: JobContext):
    await ctx.connect()

    session = AgentSession(
        vad=silero.VAD.load(),
        stt=inference.STT(
            model="deepgram/nova-3",
            language="multi",
        ),
        llm=inference.LLM(
            model="openai/gpt-4.1-mini",
        ),
        tts=inference.TTS(
            model=TTS_MODEL,
            voice=TTS_VOICE,
        ),
    )

    await session.start(agent=XenyShopifyAssistant(), room=ctx.room)
    await session.say(
        "Hello! I can help with Shopify orders and products. Please share your phone number to connect your store.",
        allow_interruptions=True,
    )


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
