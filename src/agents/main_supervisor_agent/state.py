from typing import TypedDict, Any, Dict
from src.schemas.place_order_schemas import ProductsSolicitationListSchema

class FlowSnapshot(TypedDict):
    flow_id: str
    state_context: dict[str, Any]

class SupervisorState(TypedDict):
    flow_stack: list[FlowSnapshot]