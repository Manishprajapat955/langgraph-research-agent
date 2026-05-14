"""
api/schemas.py
--------------
Pydantic models for request/response validation.
"""

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="The research question to investigate",
        examples=["What are the latest advancements in quantum computing?"]
    )


class ResearchResponse(BaseModel):
    run_id: str
    status: str


class StatusResponse(BaseModel):
    run_id: str
    status: str
    confidence_score: float = 0.0
