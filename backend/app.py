"""Small inspection API. Data ingestion is local and explicitly configured."""
from __future__ import annotations
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, String, Float, Integer, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session
from sqlalchemy.pool import StaticPool

DATABASE_URL = os.environ.get("MIM_DATABASE_URL", "sqlite:///./inspection.db")
engine = create_engine(DATABASE_URL, poolclass=StaticPool, connect_args={"check_same_thread": False}) if DATABASE_URL == "sqlite://" else create_engine(DATABASE_URL)

class Base(DeclarativeBase):
    pass

class Inspection(Base):
    __tablename__ = "inspections"
    event_id: Mapped[str] = mapped_column(String, primary_key=True)
    product_id: Mapped[str] = mapped_column(String)
    batch_id: Mapped[str] = mapped_column(String)
    label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rgb_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    depth_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    fused_score: Mapped[float | None] = mapped_column(Float, nullable=True)

class InspectionIn(BaseModel):
    event_id: str
    product_id: str
    batch_id: str
    label: int | None = None
    rgb_score: float | None = None
    depth_score: float | None = None
    fused_score: float | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    yield

app = FastAPI(title="Multimodal Industrial Monitoring", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "model_status": "requires trained checkpoints"}

@app.get("/inspections")
def inspections():
    with Session(engine) as session:
        rows = session.scalars(select(Inspection).order_by(Inspection.event_id.desc()).limit(100)).all()
        return [InspectionIn.model_validate({key: getattr(row, key) for key in InspectionIn.model_fields}).model_dump() for row in rows]

@app.post("/inspections", status_code=201)
def create_inspection(payload: InspectionIn):
    if payload.label not in (None, 0, 1):
        raise HTTPException(422, "label must be 0 or 1")
    with Session(engine) as session:
        if session.get(Inspection, payload.event_id):
            raise HTTPException(409, "event already exists")
        session.add(Inspection(**payload.model_dump()))
        session.commit()
    return payload
