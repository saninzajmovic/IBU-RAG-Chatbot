"""Two-stage retrieval-augmented chatbot for the International Burch University website."""

from .config import Settings
from .pipeline import RAGPipeline, RAGResponse

__all__ = ["RAGPipeline", "RAGResponse", "Settings"]
__version__ = "1.0.0"
