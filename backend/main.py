from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator, TypedDict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import ROOT_DIR, settings
from backend.schemas import (
    DetectRequest,
    DetectResponse,
    GenerateRequest,
    GenerateResponse,
)
from backend.watermark import WatermarkEngine, WatermarkParameters
from backend.webui_ffi import WebUIRenderer


class AppState(TypedDict):
    engine: WatermarkEngine
    renderer: WebUIRenderer


class DevelopmentStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: dict[str, object]):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = await asyncio.to_thread(
        WatermarkEngine,
        settings.model_name,
        settings.device,
        WatermarkParameters(
            green_fraction=settings.green_fraction,
            logit_bias=settings.logit_bias,
            detection_threshold=settings.detection_threshold,
        ),
    )
    renderer = WebUIRenderer(
        protocol_path=settings.protocol_path,
        library_path=settings.webui_library_path,
    )
    app.state.services = AppState(engine=engine, renderer=renderer)
    try:
        yield
    finally:
        renderer.close()


app = FastAPI(
    title="Watermark Lab",
    version="1.0.0",
    description="Local key-based statistical text watermarking demo.",
    lifespan=lifespan,
)
app.mount(
    "/assets",
    DevelopmentStaticFiles(directory=ROOT_DIR / "frontend" / "dist"),
    name="assets",
)


@app.get("/{stylesheet_name}.css", response_class=FileResponse)
async def webui_stylesheet(stylesheet_name: str) -> FileResponse:
    allowed = {"app-shell", "generate-page", "detect-page", "about-page"}
    if stylesheet_name not in allowed:
        raise HTTPException(status_code=404, detail="Stylesheet not found")
    return FileResponse(
        ROOT_DIR / "frontend" / "dist" / f"{stylesheet_name}.css",
        media_type="text/css",
        headers={"Cache-Control": "no-store"},
    )


def page_state(path: str) -> dict[str, object]:
    titles = {
        "/": "Generate · Watermark Lab",
        "/detect": "Detect · Watermark Lab",
        "/about": "About · Watermark Lab",
    }
    return {
        "pageTitle": titles.get(path, "Watermark Lab"),
        "isGeneratePage": path == "/",
        "isDetectPage": path == "/detect",
        "isAboutPage": path == "/about",
        "initialPrompt": "",
        "initialDetectText": "",
        "initialKey": "",
        "isLoading": False,
        "hasOutput": False,
        "hasResult": False,
        "detected": False,
        "errorMessage": "",
        "generatedText": "",
        "temperature": 0.8,
        "maxTokens": 96,
        "keyToggleLabel": "Show",
        "copyLabel": "Copy",
        "modelName": settings.model_name,
        "greenFractionLabel": f"{settings.green_fraction:.0%}",
        "logitBiasLabel": f"+{settings.logit_bias:.1f}",
        "generatedTokenLabel": "N/A",
        "verdictLabel": "Awaiting analysis",
        "confidenceLabel": "N/A",
        "zScore": 0,
        "zScoreLabel": "N/A",
        "thresholdLabel": f"{settings.detection_threshold:.2f}",
        "observedPercent": 0,
        "observedRatioLabel": "N/A",
        "expectedRatioLabel": f"{settings.green_fraction:.1%}",
        "analyzedTokenLabel": "N/A",
        "greenTokenLabel": "N/A",
        "pValueLabel": "N/A",
        "keyFingerprint": "N/A",
        "tokens": [],
    }


@app.get("/health")
async def health(request: Request) -> dict[str, object]:
    services: AppState = request.app.state.services
    return {
        "status": "ok",
        "model": services["engine"].model_name,
        "device": str(services["engine"].device),
        "webui_protocol": str(settings.protocol_path),
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
    services: AppState = request.app.state.services
    try:
        return await asyncio.to_thread(
            services["engine"].generate,
            payload.prompt,
            payload.secret_key,
            payload.max_tokens,
            payload.temperature,
            payload.top_p,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.post("/detect", response_model=DetectResponse)
async def detect(payload: DetectRequest, request: Request) -> DetectResponse:
    services: AppState = request.app.state.services
    try:
        return await asyncio.to_thread(
            services["engine"].detect,
            payload.text,
            payload.secret_key,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


async def render_page(path: str, request: Request) -> StreamingResponse:
    services: AppState = request.app.state.services
    chunks = services["renderer"].stream(page_state(path), path)
    return StreamingResponse(chunks, media_type="text/html")


@app.get("/", response_class=HTMLResponse)
async def generate_page(request: Request) -> StreamingResponse:
    return await render_page("/", request)


@app.get("/detect", response_class=HTMLResponse)
async def detect_page(request: Request) -> StreamingResponse:
    return await render_page("/detect", request)


@app.get("/about", response_class=HTMLResponse)
async def about_page(request: Request) -> StreamingResponse:
    return await render_page("/about", request)
