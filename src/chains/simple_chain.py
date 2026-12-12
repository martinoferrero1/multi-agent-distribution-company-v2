from typing import Any, Dict, Optional
from chains.base_chain import BaseChain
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

class SimpleChain(BaseChain):

    def __init__(self, sys_prompt_base: str, llm: BaseChatModel, inputs: Optional[Dict[str, Any]] = None, user_prompt: Optional[str] = None):
        super().__init__(sys_prompt_base, llm, inputs)
        self.user_prompt = user_prompt
    
    def _build_chat_prompt_template(self) -> ChatPromptTemplate:
        if self.user_prompt is not None:
            return ChatPromptTemplate.from_messages([
                ("system", self.sys_prompt_base),
                ("user", self.user_prompt)
            ])
        return ChatPromptTemplate.from_messages([
            ("system", self.sys_prompt_base)
        ])