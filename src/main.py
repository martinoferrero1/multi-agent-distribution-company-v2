import asyncio
import os
import uuid

async def main():
    try:
        state: DistributionState = get_initial_state()
        state["specifications_email"] = input("Please enter the customer specifications email: ").strip()

        print("Starting distribution workflow...")
        print("\n"*2)
        print("Customer specifications email: " + f"{state['specifications_email']}")

        thread_config = {"configurable": {
            "thread_id": uuid.uuid4()
        }}

        result_state = distribution_app.invoke(state, config=thread_config)

        while "__interrupt__" in result_state:
            print("\n")
            print("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
            type_msg = result_state["__interrupt__"][0].value.get("type", "unknown")
            print(f"(Message of type {type_msg} for {result_state['__interrupt__'][0].value.get('recipient', 'unknown')})")
            print(MESSAGE_FROM_AGENT)
            print(result_state["__interrupt__"][0].value["message"])

            if type_msg == "request_payment_confirmation": # simula que se devuelve el analisis de la informacion de pago desde el sistema de pagos
                q1 = "Does the customer want to cancel the order? (y/n): "
                q2 = "Enter the payment amount made (or 0 to indicate no payment): "

                cancel_payment = input(q1).strip().lower() == "y"
                if not cancel_payment:
                    try:
                        payment_amount = float(input(q2))
                    except ValueError:
                        payment_amount = 0.0
                else:
                    payment_amount = 0.0

                answer = {
                    "amount": payment_amount,
                    "cancel": cancel_payment
                }
                print(f"\n[Answer from Internal Payment System]\nThe customer {'wants to cancel the order' if cancel_payment else 'has made a payment of $' + str(payment_amount)}.")

            elif type_msg.startswith("order_products_of_"):
                input("Please press enter to simulate when the products are received by the distributing company: ")
                print("\n[Event]\n The products have been received by the distributing company.")
            else:
                answer = input("Please provide the answer to continue: ")
                print(f"\n[Answer from customer]\n{answer}")

            result_state = distribution_app.invoke(
                Command(resume=answer),
                config=thread_config
            )

        print("\n" * 2)
        print("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
        print("\n")

        print("Distribution workflow completed.")
    
    except Exception as e:
        print(f"\nAn unexpected error occurred during execution: {e}")

if __name__ == "__main__":
    asyncio.run(main())