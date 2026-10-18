"""
Teams Bot Server — Entry point.
Run with: python app.py
"""

import os
import sys
from dotenv import load_dotenv
from aiohttp import web
from aiohttp.web import Request, Response

from botbuilder.core import (
    BotFrameworkAdapter,
    BotFrameworkAdapterSettings,
    TurnContext,
)
from botbuilder.schema import Activity

from bot import HRPolicyBot

load_dotenv()

# Bot Framework adapter settings
SETTINGS = BotFrameworkAdapterSettings(
    app_id=os.getenv("MICROSOFT_APP_ID", ""),
    app_password=os.getenv("MICROSOFT_APP_PASSWORD", ""),
)
ADAPTER = BotFrameworkAdapter(SETTINGS)

# Error handler
async def on_error(context: TurnContext, error: Exception):
    print(f"\n[on_turn_error] {error}", file=sys.stderr)
    await context.send_activity("⚠️ The bot encountered an error. Please try again.")

ADAPTER.on_turn_error = on_error

# Create bot instance
BOT = HRPolicyBot()


# ------------------------------------------------------------------
# HTTP endpoint — Bot Framework sends POST requests here
# ------------------------------------------------------------------
async def messages(req: Request) -> Response:
    """Main endpoint that receives messages from Bot Framework / Emulator."""
    if "application/json" in req.headers.get("Content-Type", ""):
        body = await req.json()
    else:
        return Response(status=415)

    activity = Activity().deserialize(body)
    auth_header = req.headers.get("Authorization", "")

    response = await ADAPTER.process_activity(activity, auth_header, BOT.on_turn)
    if response:
        return Response(body=response.body, status=response.status)
    return Response(status=201)


# ------------------------------------------------------------------
# Health check
# ------------------------------------------------------------------
async def health(req: Request) -> Response:
    return Response(text="HR Policy Bot is running!", status=200)


# ------------------------------------------------------------------
# Start server
# ------------------------------------------------------------------
def init_app():
    # Allow uploads up to 50MB (default aiohttp is only 1MB)
    app = web.Application(client_max_size=50 * 1024 * 1024)
    app.router.add_post("/api/messages", messages)
    app.router.add_get("/", health)
    return app


if __name__ == "__main__":
    port = int(os.getenv("BOT_PORT", "3978"))
    print(f"=" * 50)
    print(f"  HR Policy Teams Bot")
    print(f"  Listening on http://localhost:{port}")
    print(f"  Endpoint:    http://localhost:{port}/api/messages")
    print(f"  Backend:     {os.getenv('BACKEND_URL', 'http://127.0.0.1:8000')}")
    print(f"=" * 50)
    app = init_app()
    web.run_app(app, host="localhost", port=port)
