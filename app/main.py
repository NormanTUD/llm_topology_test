from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .config import AppConfig, DataConfig
from .shapes import shape_metadata
from .trainer import TrainingSession

STATIC = Path(__file__).resolve().parent / "static"
session = TrainingSession()


class TestRequest(BaseModel):
    data: DataConfig
    count: int = 100
    seed: int = 12345
    augment: bool = True


class SampleRequest(BaseModel):
    data: DataConfig
    count: int = 5
    seed: int = 12345
    augment: bool = True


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
def favicon() -> Response:
    # 204 must not carry a body; h11 otherwise sees a Content-Length mismatch.
    return Response(status_code=204)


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


@app.post("/api/samples/generate")
async def generate_samples(request: SampleRequest) -> dict:
    try:
        return await run_in_threadpool(
            session.generate_samples,
            request.data,
            request.count,
            request.seed,
            request.augment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/model/summary")
def model_summary() -> dict:
    try:
        return session.model_summary()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/analysis")
def analysis(
    sample: int = 0,
    layer: str | None = None,
    source: str = "examples",
    epsilon: float | None = None,
    maxdim: int = 1,
    output: int = 0,
) -> dict:
    try:
        return session.analyze(
            sample_index=sample,
            layer_id=layer,
            source=source,
            epsilon=epsilon,
            maxdim=maxdim,
            output_index=output,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/mechanism")
def mechanism(quality: str = "auto") -> dict:
    try:
        return session.analyze_mechanism(quality=quality)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/test/generate")
async def generate_test(request: TestRequest) -> dict:
    try:
        return await run_in_threadpool(
            session.generate_test,
            request.data,
            request.count,
            request.seed,
            request.augment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/model/export")
def export_model() -> Response:
    try:
        data, filename = session.export_model_bytes()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/model/import")
async def import_model(request: Request) -> dict:
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Leere Modelldatei")
    try:
        return await run_in_threadpool(session.import_model_bytes, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
