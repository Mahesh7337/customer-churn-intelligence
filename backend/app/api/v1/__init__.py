from fastapi import APIRouter

from backend.app.api.v1.customers import router as customers_router
from backend.app.api.v1.dashboard import router as dashboard_router
from backend.app.api.v1.datasets import router as datasets_router
from backend.app.api.v1.explain import router as explain_router
from backend.app.api.v1.health import router as health_router
from backend.app.api.v1.models import router as models_router
from backend.app.api.v1.monitoring import router as monitoring_router
from backend.app.api.v1.predictions import router as predictions_router
from backend.app.api.v1.recommendations import router as recommendations_router
from backend.app.api.v1.segments import router as segments_router

api_router = APIRouter()
api_router.include_router(health_router, tags=["Health"])
api_router.include_router(datasets_router, tags=["Datasets"])
api_router.include_router(dashboard_router, tags=["Dashboard"])
api_router.include_router(customers_router, tags=["Customers"])
api_router.include_router(models_router, tags=["Models"])
api_router.include_router(predictions_router, tags=["Predictions"])
api_router.include_router(explain_router, tags=["Explainability"])
api_router.include_router(segments_router, tags=["Segmentation"])
api_router.include_router(recommendations_router, tags=["Retention"])
api_router.include_router(monitoring_router, tags=["Monitoring"])
