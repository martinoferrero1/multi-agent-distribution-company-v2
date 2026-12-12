from abc import ABC, abstractmethod
from typing import Dict, Optional, Any
from langchain_core.language_models.chat_models import BaseChatModel
from shared.schemas import Provider


class ProviderFactory(ABC):

    _llm_instances: Dict[str, BaseChatModel] = {}
    _embedding_instances: Dict[str, Any] = {}
    _provider: Optional[Provider] = None

    @classmethod
    def get_llm_model_instance(
        cls, llm_model: str, temperature: Optional[float]
    ) -> BaseChatModel:
        key = cls._get_llm_instance_key(cls._provider, llm_model, temperature)

        if key not in cls._llm_instances:
            cls._llm_instances[key] = cls._build_llm(cls._provider, llm_model, temperature)

        return cls._llm_instances[key]

    @classmethod
    def get_embedding_model_instance(
        cls, embedding_model: str
    ):
        key = cls._get_embedding_instance_key(cls._provider, embedding_model)

        if key not in cls._embedding_instances:
            cls._embedding_instances[key] = cls._build_embedding(cls._provider, embedding_model)

        return cls._embedding_instances[key]

    @classmethod
    @abstractmethod
    def _build_llm(
        cls, llm_model: str, temperature: Optional[float]
    ) -> BaseChatModel:
        pass

    @classmethod
    @abstractmethod
    def _build_embedding(
        cls, embedding_model: str
    ):
        pass

    @classmethod
    def _get_llm_instance_key(
        cls, llm_model: str, temperature: Optional[float]
    ) -> str:
        temp = temperature if temperature is not None else "default"
        return f"{cls._provider}:{llm_model}:{temp}"

    @classmethod
    def _get_embedding_instance_key(
        cls, embedding_model: str
    ) -> str:
        return f"{cls._provider}:{embedding_model}"