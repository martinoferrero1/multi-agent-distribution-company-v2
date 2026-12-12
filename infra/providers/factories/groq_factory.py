from typing import Optional
from langchain_groq import ChatGroq
from infra.providers.factories.base_factory import ProviderFactory
from langchain_core.language_models.chat_models import BaseChatModel
from shared.schemas import Provider

class GroqFactory(ProviderFactory):
    
    _provider: Optional[Provider] = Provider.groq

    @classmethod
    def _build_llm(cls, llm_model: str, temperature: float = None) -> BaseChatModel:
        return ChatGroq(model=llm_model, temperature=temperature)