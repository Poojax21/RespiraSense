# ═══════════════════════════════════════════════════════════════════════════════
#  RespiraSense AI — main.py
#  Entry point: starts FastAPI server, mounts all routes, serves frontend UI
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ── Make sure sub-packages are importable when running from project root ───────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# ── Import routers ─────────────────────────────────────────────────────────────
from backend.api.routes import router
from backend.api.visualization_routes import viz_router

# ══════════════════════════════════════════════════════════════════════════════
#  Lifespan — replaces deprecated @app.on_event("startup")
# ══════════════════════════════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────────
    print()
    print("+----------------------------------------------+")
    print("|        RespiraSense AI  -  v1.0.0           |")
    print("|----------------------------------------------|")
    print("|  UI      ->  http://localhost:8000            |")
    print("|  Swagger ->  http://localhost:8000/docs       |")
    print("|  Health  ->  http://localhost:8000/health     |")
    print("+----------------------------------------------+")
    print()
    yield
    # ── Shutdown (runs when server stops) ─────────────────────────────────────
    print()
    print("RespiraSense AI server stopped.")

# ══════════════════════════════════════════════════════════════════════════════
#  Create FastAPI app
# ══════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="RespiraSense AI",
    description=(
        "Explainable Respiratory Disease Diagnosis System — "
        "Bayesian inference + symbolic logic + XAI"
    ),
    version="1.0.0",
    lifespan=lifespan,        # modern replacement for on_event
    docs_url="/docs",         # Swagger UI  →  http://localhost:8000/docs
    redoc_url="/redoc",       # ReDoc UI    →  http://localhost:8000/redoc
)

# ══════════════════════════════════════════════════════════════════════════════
#  CORS — allow browser to call the API from any origin
#  (needed when opening the HTML file directly from the filesystem)
# ══════════════════════════════════════════════════════════════════════════════
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # restrict to specific domains in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ══════════════════════════════════════════════════════════════════════════════
#  Static files — serve frontend and uploads
# ══════════════════════════════════════════════════════════════════════════════
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

if not os.path.exists(UPLOADS_DIR):
    os.makedirs(UPLOADS_DIR)
app.mount("/static/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")

# ══════════════════════════════════════════════════════════════════════════════
#  Root route — serve the main UI at http://localhost:8000
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/", tags=["Frontend"])
def serve_ui():
    """Serve the RespiraSense AI frontend."""
    html_path = os.path.join(FRONTEND_DIR, "RespiraSense-AI-UI.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return JSONResponse(
        status_code=404,
        content={
            "error": "Frontend file not found.",
            "hint": "Place RespiraSense-AI-UI.html inside the /frontend folder.",
            "api_docs": "http://localhost:8000/docs",
        },
    )

# ══════════════════════════════════════════════════════════════════════════════
#  Favicon — stops the 404 log spam for favicon.ico
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    favicon_path = os.path.join(FRONTEND_DIR, "favicon.ico")
    if os.path.exists(favicon_path):
        return FileResponse(favicon_path)
    return JSONResponse(status_code=204, content={})

# ══════════════════════════════════════════════════════════════════════════════
#  Include API routers
#  Main routes  →  /predict, /health, /symptoms, /diseases, /rules ...
#  Viz routes   →  /viz/heatmap, /viz/network, /viz/similarity ...
# ══════════════════════════════════════════════════════════════════════════════
app.include_router(router)
app.include_router(viz_router)

# ══════════════════════════════════════════════════════════════════════════════
#  Run with uvicorn when executed directly:  python main.py
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,           # auto-reload on file changes (dev mode)
        reload_dirs=[BASE_DIR],
    )