from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage

@tool
def place_order_agent(question: str) -> str:
    print("\nDelegating to Place Order Agent ---")
    initial_state = {"messages": [HumanMessage(content=question)]}
    #invocar al agente especializado
    result = final_state['messages'][-1].content

    return final_answer

supervisor_tools = [
    place_order_agent
]