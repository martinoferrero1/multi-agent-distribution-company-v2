from state import PlaceOrderState
from typing import Literal
from consts import MAX_PAYMENT_ATTEMPTS

def route_by_payment_situation(state: PlaceOrderState) -> Literal["payment_completed", "payment_incomplete", "payment_failed"]:
	"""
	Determine the next route based on the current payment status.
	"""
	payment_status = state.get("payment_status")
	total_order_price = state["supplier_solicitations"]["order_sell_price"]

	#print("Current payment status:", payment_status)
	if payment_status.get("cancel", False): # aunque es un caso muy raro, si se detectara una cancelacion a la vez que se completa el pago, se da prioridad a la cancelacion y se retorna el dinero
		return "payment_failed"
	elif payment_status["amount_paid"] >= total_order_price:
		return "payment_completed"
	elif payment_status["attempts"] > MAX_PAYMENT_ATTEMPTS: # si se supera la cantidad pero en ese momento se completa el pago, se acepta igual (por eso no hago un OR con el primero, para chequear lo otro primero)
		return "payment_failed"
	else:
		return "payment_incomplete"