import time
import logging
from fastapi import Request
from pathlib import Path
from src.monitoring.metrics import REQUEST_COUNT, REQUEST_LATENCY

Path("logs").mkdir(exist_ok=True)

logging.basicConfig(
    filename="logs/api.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)


async def log_requests(request: Request, call_next):
    start_time = time.time()

    response = await call_next(request)

    latency_ms = (time.time() - start_time) * 1000
    endpoint = request.url.path

    # logging
    logger.info(
        f"{request.method} {endpoint} "
        f"status={response.status_code} "
        f"latency_ms={latency_ms:.2f}"
    )

    # prometheus metrics
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        http_status=response.status_code
    ).inc()

    REQUEST_LATENCY.labels(
        endpoint=endpoint
    ).observe(latency_ms)

    return response
