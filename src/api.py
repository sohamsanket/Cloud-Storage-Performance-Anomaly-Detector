"""Read-only HTTP access to saved storage detector runs."""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

import sqlalchemy as sa
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel

from storage import database, incidents, predictions, readings, runs, streams, keys


@asynccontextmanager
async def lifespan(app):
    engine = database()
    app.state.engine = engine
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(title="Cloud Storage Performance Anomaly Detector", lifespan=lifespan)


@app.exception_handler(sa.exc.SQLAlchemyError)
async def database_error(request, error):
    return JSONResponse(status_code=503, content={"detail": "Storage database unavailable."})


class Run(BaseModel):
    run_id: str
    created_at: datetime


class Observation(BaseModel):
    run_id: str
    cloud_provider: str
    cluster_id: str
    timestamp: datetime


class Metric(Observation):
    latency_ms: float
    iops: float
    throughput_mbps: float
    cpu_percent: float
    queue_depth: int
    split: str
    is_injected_anomaly: bool
    anomaly_type: str


class Prediction(Observation):
    anomaly_score: float
    predicted_anomaly: bool
    forest_score: float | None
    rolling_z_margin: float | None
    alert_reason: str | None


class Incident(Observation):
    closed: datetime | None
    peak_score: float
    readings: int


Limit = Annotated[int, Query(ge=1, le=1000)]
Offset = Annotated[int, Query(ge=0)]
latest = sa.select(runs).order_by(runs.c.created_at.desc(), runs.c.run_id)


@app.get("/health")
def health(request: Request):
    """Check connectivity and availability of the storage schema."""
    with request.app.state.engine.connect() as connection:
        for table in (runs, readings, predictions, incidents):
            connection.execute(sa.select(table).limit(0))
    return {"status": "ok"}


@app.get("/runs")
def list_runs(request: Request, limit: Limit = 100, offset: Offset = 0) -> list[Run]:
    """List saved imports, newest first."""
    with request.app.state.engine.connect() as connection:
        return connection.execute(latest.limit(limit).offset(offset)).mappings().all()


class Filters:
    def __init__(self, request: Request, run_id: str | None = None,
                 cloud_provider: str | None = None, cluster_id: str | None = None,
                 start: AwareDatetime | None = None, end: AwareDatetime | None = None,
                 limit: Limit = 100, offset: Offset = 0):
        if start and end and start >= end:
            raise HTTPException(422, "End must be later than start.")
        self.engine = request.app.state.engine
        self.run_id = run_id
        self.provider = cloud_provider
        self.cluster = cluster_id
        self.start = start
        self.end = end
        self.limit = limit
        self.offset = offset

    def fetch(self, table, *conditions):
        with self.engine.connect() as connection:
            run = latest.limit(1)
            if self.run_id is not None:
                run = run.where(runs.c.run_id == self.run_id)
            selected = connection.scalar(run)
            if selected is None:
                raise HTTPException(404, "No matching storage run.")
            columns = table.c
            query = sa.select(table).where(columns.run_id == selected, *conditions)
            if self.provider is not None:
                query = query.where(columns.cloud_provider == self.provider)
            if self.cluster is not None:
                query = query.where(columns.cluster_id == self.cluster)
            if self.start:
                query = query.where(columns.timestamp >= self.start)
            if self.end:
                query = query.where(columns.timestamp < self.end)
            query = query.order_by(columns.timestamp.desc(), columns.cloud_provider, columns.cluster_id)
            return connection.execute(query.limit(self.limit).offset(self.offset)).mappings().all()


Selection = Annotated[Filters, Depends()]


@app.get("/metrics")
def metrics(filters: Selection) -> list[Metric]:
    """Retrieve raw readings for the selected run, including training rows."""
    return filters.fetch(readings)


@app.get("/predictions")
def scores(filters: Selection, alerts_only: bool = False) -> list[Prediction]:
    """Retrieve scored observations and their alert explanations."""
    if alerts_only:
        return filters.fetch(predictions, predictions.c.predicted_anomaly.is_(True))
    return filters.fetch(predictions)


@app.get("/incidents")
def history(filters: Selection, open_only: bool = False) -> list[Incident]:
    """Filter by opening time. Open incidents have no closing timestamp in the saved run."""
    if open_only:
        return filters.fetch(incidents, incidents.c.closed.is_(None))
    return filters.fetch(incidents)


class LiveReading(Metric):
    anomaly_score: float | None
    alert_reason: str | None


class Snapshot(BaseModel):
    run_id: str
    position: int
    updated_at: datetime
    history: list[LiveReading]
    incidents: list[Incident]


@app.get("/live")
def live(request: Request, limit: Limit = 72) -> Snapshot:
    """Current stream, recent observations and ten latest incidents, newest first."""
    engine = request.app.state.engine
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        if not sa.inspect(connection).has_table(streams.name):
            raise HTTPException(404, "Start the monitoring worker first.")
        stream = connection.execute(sa.select(streams).where(streams.c.position > 0).order_by(
            streams.c.updated_at.desc()).limit(1)).first()
        if stream is None:
            raise HTTPException(404, "Waiting for the first observation.")
        joined = readings.outerjoin(predictions, sa.and_(*(readings.c[k] == predictions.c[k] for k in keys)))
        recent = sa.select(readings, predictions.c.anomaly_score, predictions.c.alert_reason).select_from(
            joined).where(readings.c.run_id == stream.run_id).order_by(readings.c.timestamp.desc()).limit(limit)
        events = sa.select(incidents).where(incidents.c.run_id == stream.run_id).order_by(
            incidents.c.timestamp.desc()).limit(10)
        return Snapshot(run_id=stream.run_id, position=stream.position, updated_at=stream.updated_at,
                        history=connection.execute(recent).mappings().all(),
                        incidents=connection.execute(events).mappings().all())
