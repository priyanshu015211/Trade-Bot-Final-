import asyncio
import time as _time
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import get_settings
from backend.database.connection import engine, SessionLocal
from backend.database.models import Base
from backend.mt5_connector import mt5_connector
from backend.trade_executor import trade_executor
from backend.signal_engine import generate_signal
from backend.status_manager import bot_status
from backend.routes.candles import router as candles_router
from backend.routes.confidence import router as confidence_router
from backend.routes.status import router as status_router
from backend.routes.trades import router as trades_router
from backend.websocket.candle_stream import stream_candles
from backend.websocket.trade_stream import stream_trade_updates

app = FastAPI(title="AI XAUUSD Trading Backend", version="1.0.0")
settings = get_settings()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(candles_router)
app.include_router(confidence_router)
app.include_router(status_router)
app.include_router(trades_router)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")

# ---------------------------------------------------------------------------
# Candle fetch throttle cache
# Minimum seconds between fetches per timeframe. M15 candles close every
# 900s, H1 every 3600s, H4 every 14400s — fetching every second is wasteful.
# We re-check M15 every 60s, H1 every 5m, H4 every 10m to catch new closes
# quickly without hammering the MT5 API.
# ---------------------------------------------------------------------------
_FETCH_INTERVAL: dict[str, int] = {"M15": 60, "H1": 300, "H4": 600}
_last_fetch_at: dict[str, float] = {"M15": 0.0, "H1": 0.0, "H4": 0.0}
_candle_cache: dict[str, list] = {"M15": [], "H1": [], "H4": []}


def _get_candles_cached(tf: str) -> list:
    """Return cached candles, fetching from MT5 only when the interval has elapsed."""
    if (_time.monotonic() - _last_fetch_at[tf]) >= _FETCH_INTERVAL[tf]:
        _candle_cache[tf] = mt5_connector.get_candles(tf)
        _last_fetch_at[tf] = _time.monotonic()
    return _candle_cache[tf]


async def trading_engine_loop():
    """Background task to drive trading logic independently of web/socket traffic."""
    # Tracks the open time of the last M15 candle we ran the signal on.
    # Signal only re-runs when a new candle has closed — not on every tick.
    last_signal_candle_time: int = 0

    while True:
        try:
            with SessionLocal() as db:
                # 1. Reconcile first — verify broker is the source of truth.
                #    Detects any external closes (margin call, TP/SL hit while
                #    loop was delayed, manual close from MT5 terminal) within
                #    one tick cycle (~1 second).
                trade_executor.reconcile_with_mt5(db)

                bot_status.current_message = "Collecting real-time MT5 price data..."
                tick = mt5_connector.get_tick()
                bot_status.last_tick = tick

                bot_status.current_message = "Analyzing momentum structure..."
                trade_executor.update_trade(tick["last"], db)

                # 2. Fetch M15 candles on interval (every 60s max).
                #    Use the second-to-last bar as the latest *closed* candle —
                #    the last bar is still forming.
                candles_m15 = _get_candles_cached("M15")
                latest_closed_time = candles_m15[-2]["time"] if len(candles_m15) >= 2 else 0

                # 3. Only re-run the full signal ensemble when a new M15
                #    candle has actually closed. Avoids running the 39-feature
                #    model on stale data every second.
                if latest_closed_time > last_signal_candle_time:
                    last_signal_candle_time = latest_closed_time

                    candles_h1 = _get_candles_cached("H1")
                    candles_h4 = _get_candles_cached("H4")

                    bot_status.current_message = "Running 39-feature ensemble..."
                    signal = generate_signal(candles_m15, candles_h1, candles_h4)
                    bot_status.last_full_signal = signal
                    bot_status.last_signal = signal["signal"]
                    bot_status.last_conf = signal["confidence"]

                    print(f"[AI ENGINE] New M15 candle — Signal: {signal['signal']} Confidence: {signal['confidence']}%")

                    if trade_executor.active_trade is None and trade_executor.auto_trade_enabled:
                        bot_status.current_message = "Trade confidence ready"
                        print(f"[AI ENGINE] Evaluated signal: {signal['signal']} (Confidence: {signal['confidence']}%) - Threshold: {settings.confidence_threshold}%")
                        trade_executor.maybe_open_trade(signal, tick["last"], db)
                    else:
                        bot_status.current_message = "Trade confidence ready"
                else:
                    # No new candle — tick update only, skip signal recompute
                    bot_status.current_message = "Trade confidence ready"

        except Exception as e:
            bot_status.current_message = f"Engine Error: {str(e)[:30]}..."
            await asyncio.sleep(2)
        await asyncio.sleep(1)


@app.on_event("startup")
async def startup_event():
    Base.metadata.create_all(bind=engine)
    mt5_connector.connect()
    with SessionLocal() as db:
        trade_executor.sync_active_trade(db)
    asyncio.create_task(trading_engine_loop())


@app.get("/")
def root():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"service": "ai-xauusd-trading-backend", "symbol": settings.symbol})


@app.get("/mt5-login")
def mt5_login_page():
    login_file = FRONTEND_DIR / "mt5-login.html"
    if login_file.exists():
        return FileResponse(login_file)
    return JSONResponse({"error": "mt5-login.html not found in frontend/"}, status_code=404)


@app.websocket("/ws/candles")
async def ws_candles(websocket: WebSocket):
    await stream_candles(websocket)


@app.websocket("/ws/trade-updates")
async def ws_trade_updates(websocket: WebSocket):
    await stream_trade_updates(websocket)


@app.websocket("/ws/status")
async def ws_status(websocket: WebSocket):
    from backend.session_detector import detect_market_session
    from backend.status_manager import bot_status
    await websocket.accept()
    while True:
        try:
            acc = mt5_connector.get_account_info()
            await websocket.send_json(
                {
                    "type": "status",
                    "mt5": mt5_connector.status,
                    "balance": acc.get("balance"),
                    "equity": acc.get("equity"),
                    "message": bot_status.current_message,
                    "session": detect_market_session(),
                }
            )
            await asyncio.sleep(1)
        except Exception:
            break


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=settings.uvicorn_host, port=settings.uvicorn_port, reload=True)