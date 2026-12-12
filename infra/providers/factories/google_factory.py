from typing import Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from infra.providers.factories.base_factory import ProviderFactory
from langchain_core.language_models.chat_models import BaseChatModel
from shared.schemas import Provider

class GoogleFactory(ProviderFactory):
    
    _provider: Optional[Provider] = Provider.google

    @classmethod
    def _build_llm(cls, llm_model: str, temperature: float = None) -> BaseChatModel:
        return ChatGoogleGenerativeAI(model=llm_model, temperature=temperature)