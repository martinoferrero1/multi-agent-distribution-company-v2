from enum import Enum
from pydantic import BaseModel

class ModelConfig(BaseModel):
    model: str
    provider: str

class LLMConfig(ModelConfig):
    temperature: float | None = None

class Provider(str, Enum):
    google = "google"
    groq = "groq"

class ChainType(str, Enum):
    raw_extraction = "raw_extraction"