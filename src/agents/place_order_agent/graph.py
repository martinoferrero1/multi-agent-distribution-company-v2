from langgraph.graph import StateGraph, START, END
from state import PlaceOrderState
from langgraph.checkpoint.memory import MemorySaver
from routes import route_by_payment_situation

distribution_workflow = StateGraph(PlaceOrderState)

distribution_workflow.add_node("extract_raw_specified_products", extract_raw_specified_products)
distribution_workflow.add_node("ask_for_new_specifications_email", ask_for_new_specifications_email)
distribution_workflow.add_node("compare_specifications_with_catalog", compare_specifications_with_catalog)
distribution_workflow.add_node("select_final_solicitations", select_final_solicitations)
distribution_workflow.add_node("generate_solicitations_detected_message", generate_solicitations_detected_message)
distribution_workflow.add_node("ask_options_choosen_confirmation", ask_options_choosen_confirmation)
distribution_workflow.add_node("process_customer_conf_options_choosen", process_customer_conf_options_choosen)
distribution_workflow.add_node("generate_request_retry_solicitations_msg", generate_request_retry_solicitations_msg)
distribution_workflow.add_node("update_options_choosen_after_accept", update_options_choosen_after_accept)
distribution_workflow.add_node("get_supplier_solicitations", get_supplier_solicitations)
distribution_workflow.add_node("generate_found_products_message", generate_found_products_message)
distribution_workflow.add_node("ask_found_products_confirmation", ask_found_products_confirmation)
distribution_workflow.add_node("process_customer_conf_found_products", process_customer_conf_found_products)
distribution_workflow.add_node("generate_request_retry_found_products_msg", generate_request_retry_found_products_msg)
distribution_workflow.add_node("requests_products_from_each_supplier", requests_products_from_each_supplier)
distribution_workflow.add_node("ask_for_payment", ask_for_payment)
distribution_workflow.add_node("update_products_stock_on_completion", update_products_stock_on_completion)
distribution_workflow.add_node("schedule_delivery_date_and_products_details", schedule_delivery_date_and_products_details)
distribution_workflow.add_node("send_completion_msg", send_completion_msg)
distribution_workflow.add_node("cancel_order", cancel_order)
distribution_workflow.add_node("update_product_stock_after_payment_cancellation", update_product_stock_after_payment_cancellation)
distribution_workflow.add_node("process_modifications", process_modifications)

distribution_workflow.add_edge(START, "extract_raw_specified_products")

distribution_workflow.add_conditional_edges(
	"extract_raw_specified_products",
	lambda state: state["raw_specifications_extracted"] is None or state["raw_specifications_extracted"].products is None or len(state["raw_specifications_extracted"].products) == 0,
	{
		True: "ask_for_new_specifications_email", # para solicitar que se reenvien las especificaciones si no se pudo extraer ninguna
		False: "compare_specifications_with_catalog",
	}
)

distribution_workflow.add_edge("ask_for_new_specifications_email", "extract_raw_specified_products")
distribution_workflow.add_edge("compare_specifications_with_catalog", "select_final_solicitations")
distribution_workflow.add_edge("select_final_solicitations", "generate_solicitations_detected_message")
distribution_workflow.add_edge("generate_solicitations_detected_message", "ask_options_choosen_confirmation")
distribution_workflow.add_edge("ask_options_choosen_confirmation", "process_customer_conf_options_choosen")

distribution_workflow.add_conditional_edges(
	"process_customer_conf_options_choosen",
	lambda state: state["customer_conf_intent"],
	{
		"accept": "update_options_choosen_after_accept",
		"cancel": "cancel_order",
		"modify": "process_modifications",
		"retry": "generate_request_retry_solicitations_msg",
	}
)

distribution_workflow.add_edge("generate_request_retry_solicitations_msg", "ask_options_choosen_confirmation")
distribution_workflow.add_edge("process_modifications", "compare_specifications_with_catalog")
distribution_workflow.add_edge("update_options_choosen_after_accept", "get_supplier_solicitations")
distribution_workflow.add_edge("get_supplier_solicitations", "generate_found_products_message")
distribution_workflow.add_edge("generate_found_products_message", "ask_found_products_confirmation")
distribution_workflow.add_edge("ask_found_products_confirmation", "process_customer_conf_found_products")

distribution_workflow.add_conditional_edges(
	"process_customer_conf_found_products",
	lambda state: state["customer_conf_intent"],
	{
		"accept": "requests_products_from_each_supplier",
		"cancel": "cancel_order",
		"modify": "process_modifications",
		"retry": "generate_request_retry_found_products_msg",
	}
)

distribution_workflow.add_edge("generate_request_retry_found_products_msg", "ask_found_products_confirmation")
distribution_workflow.add_edge("requests_products_from_each_supplier", "ask_for_payment")

distribution_workflow.add_conditional_edges(
	"ask_for_payment",
	route_by_payment_situation,
	{
		"payment_completed": "update_products_stock_on_completion",
		"payment_incomplete": "ask_for_payment",
		"payment_failed": "update_product_stock_after_payment_cancellation",
	}
)

distribution_workflow.add_edge("update_products_stock_on_completion", "schedule_delivery_date_and_products_details")
distribution_workflow.add_edge("schedule_delivery_date_and_products_details", "send_completion_msg")
distribution_workflow.add_edge("update_product_stock_after_payment_cancellation", "cancel_order")

distribution_workflow.add_edge("send_completion_msg", END)
distribution_workflow.add_edge("cancel_order", END)

checkpointer = MemorySaver()

distribution_app = distribution_workflow.compile(checkpointer=checkpointer)
