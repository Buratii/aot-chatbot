from pydantic import BaseModel, Field

class RetrievedSource(BaseModel):
    reference: int
    chunk_id: str
    title: str
    section: str
    source: str
    content: str
    score: float

class RAGResult(BaseModel):
    answer: str
    sources: list[RetrievedSource] = Field(
        default_factory=list
    )