from abc import ABC, abstractmethod
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from typing import Any, Dict, Optional

class BaseChain(ABC):

    def __init__(self, sys_prompt_base: str, llm: BaseChatModel, inputs: Optional[Dict[str, Any]] = None):
        self.inputs = inputs
        self.llm = llm
        self.sys_prompt_base = sys_prompt_base
    
    def invoke(self) -> Any:
        try:
            chat_prompt = self._build_chat_prompt_template()
            chain = chat_prompt | self.llm
            return chain.invoke(self.inputs)
        except Exception as e:
            raise ValueError(f"Error invoking chain: {e}")
    
    @abstractmethod
    def _build_chat_prompt_template(self) -> ChatPromptTemplate:
        pass