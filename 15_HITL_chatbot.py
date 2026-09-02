from typing import Annotated, TypedDict

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langgraph.types import interrupt, Command
import requests
import os

from dotenv import load_dotenv
load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

# tools
@tool
def get_stock_price(symbol: str) -> dict:
    """
        Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
        using Alpha Vantage with API key in the URL
    """
    ALPHA_VANTAGE_KEY = os.environ["ALPHA_VANTAGE_KEY"]
    url = f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={symbol}&apikey={ALPHA_VANTAGE_KEY}"
    r = requests.get(url)
    return r.json()

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP
    before confirming the purchase , this tool will interrupt and wait for a human decision ("yes"/ anything else)
    """
    # this pauses the graph and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"purchase order placed for {quantity} shares of {symbol}",
            "symbol": symbol,
            "quantity": quantity
        }

    else:
        return {
            "status": "cancelled",
            "message": f"purchase order decliend by human for {quantity} shares of {symbol}",
            "symbol": symbol,
            "quantity": quantity
        }

tools = [get_stock_price, purchase_stock]
model_with_tools = model.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call"""
    messages = state["messages"]
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

memory = MemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=memory)

if __name__ == "__main__":
    # use a fixed thread id so the conversation is persisted
    thread_id = "demo-thread"

    while True:
        user_input = input("YOU: ")
        if user_input.lower().strip() in {"exit", "quit"}:
            print("Goodbye !!")
            break

        state = {"messages": [HumanMessage(content=user_input)]}

        result = chatbot.invoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )

        interrupts = result.get("__interrupt__", [])

        if interrupts:
            prompt_to_human = interrupts[0].value
            print(f"HITL: {prompt_to_human}")
            decision = input("YOUR DECISION: ").strip().lower()

            result = chatbot.invoke(
                Command(resume=decision),
                config={"configurable": {"thread_id": thread_id}}
            )

        messages = result["messages"]
        last_msg = messages[-1]
        print(f"BOT: {last_msg.content}\n")