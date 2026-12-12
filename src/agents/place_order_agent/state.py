from typing import TypedDict, Any, Dict
from agents.place_order_agent.schemas import ProductsSolicitationListSchema

class PlaceOrderState(TypedDict):
	first_answer: bool
	specifications_email: str
	raw_specifications_extracted: ProductsSolicitationListSchema
	semantic_matches: Dict[str, Any]
	options_choosen: Dict[str, Any]
	solicitations_detected_message: Dict[str, Any]
	customer_conf: str
	customer_conf_intent: str
	supplier_solicitations: Dict[tuple, Any]
	found_products_message: Dict[str, Any]
	payment_status: Dict[str, Any]
	estimated_delivery_dates: Dict[str, Any]