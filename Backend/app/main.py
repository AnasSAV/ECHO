import asyncio
import os
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .core.disconnect import CancelOnDisconnect
from .core.session import SessionMiddleware
from .core.limits import BodySizeLimitMiddleware
from .core.visitors import VisitorLimits
from .core.settings import settings
from .core.logging_config import configure_logging

configure_logging()

from .api.routes import session as session_routes, results as results_routes, inferences as inferences_routes, transcripts as transcripts_routes, emotions as emotions_routes, upload as upload_routes, health as health_routes
from .api.routes import embeddings as embeddings_routes, audio_features as audio_features_routes, attention as attention_routes, evaluation as evaluation_routes, jobs as jobs_routes, own_models as own_models_routes, probe as probe_routes, voices as voices_routes, assistant as assistant_routes
from .api.routes import datasets as datasets_routes, saliency as saliency_routes, perturbations as perturbations_routes, dataset_management as dataset_management_routes, debug as debug_routes

from .services import jobs, own_models
from .services.custom_dataset_service import import_json_datasets


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.MAX_GPU_MEMORY_GB:
        from .services.model_loader_service import limit_gpu_memory
        await asyncio.to_thread(limit_gpu_memory, settings.MAX_GPU_MEMORY_GB)
    names = [n.strip() for n in settings.PRELOAD_MODELS.split(",") if n.strip()]
    if names:
        # In the background: the server answers requests while the models load
        from .services.model_loader_service import preload_models
        threading.Thread(target=preload_models, args=(names,), name="preload-models", daemon=True).start()
    sweeper = None
    if settings.UPLOAD_SWEEP_INTERVAL_SECONDS > 0:
        from .services.upload_cleanup import sweep_periodically
        sweeper = asyncio.create_task(sweep_periodically(settings.UPLOAD_SWEEP_INTERVAL_SECONDS))
    await asyncio.to_thread(own_models.remove_leftovers)
    keeper = asyncio.create_task(own_models_routes.let_go_periodically())
    await asyncio.to_thread(import_json_datasets)
    jobs.restore()
    yield
    keeper.cancel()
    own_models.shut_down()
    await jobs.shut_down()
    if sweeper:
        sweeper.cancel()


app = FastAPI(title="ECHO API", version="2.0.0", lifespan=lifespan)

# Configure CORS origins - default to common development origins if not set
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "")
if allowed_origins_env:
    origins = [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]
else:
    # Default development origins
    origins = [
        "http://localhost:3000",
        "http://localhost:8080", 
        "http://127.0.0.1:8080"
    ]

# Starlette runs the last-added middleware first: CORS is outermost so that every
# response (including 413s from the size limit) carries CORS headers.
app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.MAX_REQUEST_MB * 1024 * 1024)
app.add_middleware(SessionMiddleware)
# Before a session is made, as those take up room as well
app.add_middleware(VisitorLimits)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,       
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Length", "Content-Range", "Accept-Ranges"],
)
# Outside of everything, as it cancels the whole handling of a request
app.add_middleware(CancelOnDisconnect, prefixes=("/inferences/", "/saliency/", "/robustness", "/evaluation", "/probe", "/voices", "/assistant"))


app.include_router(session_routes.router, tags=["Session"])
app.include_router(results_routes.router, tags=["Results"])
app.include_router(inferences_routes.router, tags=["Inferences"])
app.include_router(own_models_routes.router, tags=["Own models"])
app.include_router(transcripts_routes.router, tags=["Inferences"])
app.include_router(emotions_routes.router, tags=["Inferences"])
app.include_router(embeddings_routes.router, tags=["Inferences"])
app.include_router(audio_features_routes.router, tags=["Inferences"])
app.include_router(attention_routes.router, tags=["Inferences"])
app.include_router(evaluation_routes.router, tags=["Evaluation"])
app.include_router(probe_routes.router, tags=["Evaluation"])
app.include_router(voices_routes.router, tags=["Voices"])
app.include_router(assistant_routes.router, tags=["Assistant"])
app.include_router(jobs_routes.router, tags=["Jobs"])
app.include_router(upload_routes.router, tags=["Upload"])
app.include_router(dataset_management_routes.router, prefix="/upload", tags=["Dataset Management"])
app.include_router(datasets_routes.router, tags=["Datasets"])
app.include_router(saliency_routes.router, tags=["Saliency"])
app.include_router(perturbations_routes.router, tags=["Perturbations"])
app.include_router(health_routes.router, tags=["Health"])
if settings.ENABLE_DEBUG_ROUTES:
    app.include_router(debug_routes.router, tags=["Debug"])
