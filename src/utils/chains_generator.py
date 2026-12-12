from config.settings import Settings
from agents.place_order_agent.schemas import ProductsSolicitationListSchema
from typing import Optional, Any
from utils.models_generator import get_llm_model
from chains.simple_chain import SimpleChain

def get_raw_extraction_chain(settings: Settings, specifications_text: str) -> SimpleChain:
    sys_prompt = build_sys_prompt(
        base_prompt_path="agents/place_order_agent/prompts/raw_extraction/system_prompt.txt",
        examples_prompt_path="agents/place_order_agent/prompts/raw_extraction/examples.txt",
        include_examples=settings.INCLUDE_PROMPT_EXAMPLES
    )
    user_prompt = get_prompt_from_path(
        path="agents/place_order_agent/prompts/raw_extraction/user_prompt.txt")
    llm_model = get_llm_model(settings).with_structured_output(ProductsSolicitationListSchema)
    return SimpleChain(sys_prompt_base=sys_prompt, llm=llm_model, inputs={"specifications_text": specifications_text}, user_prompt=user_prompt)
    
def get_prompt_from_path(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as file:
        prompt = file.read()
    return prompt

def build_sys_prompt(base_prompt_path: str, examples_prompt_path: Optional[str], include_examples: bool) -> str:
    base_prompt = get_prompt_from_path(base_prompt_path)
    if include_examples and examples_prompt_path:
        examples_prompt = get_prompt_from_path(examples_prompt_path)
        return f"{base_prompt}\n{examples_prompt}"
    return base_prompt