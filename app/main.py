from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import AppConfig
from .shapes import shape_metadata
from .trainer import TrainingSession

STATIC = Path(__file__).resolve().parent / "static"
session = TrainingSession()


class Hub:
    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[WebSocket] = set()
        self.queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=64)

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def add(self, ws: WebSocket) -> None:
        self.clients.add(ws)

    def remove(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    def publish(self, payload: dict) -> None:
        if self.loop is None:
            return
        try:
            self.loop.call_soon_threadsafe(self._put, payload)
        except RuntimeError:
            pass

    def _put(self, payload: dict) -> None:
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    async def run(self) -> None:
        while True:
            payload = await self.queue.get()
            dead: list[WebSocket] = []
            for ws in list(self.clients):
                try:
                    await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self.clients.discard(ws)


hub = Hub()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    hub.bind(asyncio.get_running_loop())
    session.set_emit(hub.publish)
    task = asyncio.create_task(hub.run())
    try:
        yield
    finally:
        session.shutdown()
        task.cancel()


app = FastAPI(title="Topo Lab", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico")
def favicon() -> JSONResponse:
    return JSONResponse(status_code=204, content=None)


@app.get("/api/state")
def state() -> dict:
    return {
        **session.state(),
        "shapes": shape_metadata(),
    }


@app.post("/api/config")
def set_config(cfg: AppConfig) -> dict:
    session.apply_config(cfg)
    return session.config_state()


@app.post("/api/session/start")
def start() -> dict:
    return session.start()


@app.post("/api/session/pause")
def pause() -> dict:
    return session.pause()


@app.post("/api/session/reset")
def reset() -> dict:
    return session.reset()


@app.post("/api/preview")
def preview() -> dict:
    return session.preview()


@app.websocket("/ws")
async def websocket(ws: WebSocket) -> None:
    await ws.accept()
    hub.add(ws)
    try:
        initial = {
            "type": "init",
            **session.state(),
            "shapes": shape_metadata(),
        }
        await ws.send_json(initial)
        while True:
            message = await ws.receive_text()
            if message == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        hub.remove(ws)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
