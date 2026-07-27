from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_community.tools import DuckDuckGoSearchRun
import requests
import sqlite3

import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "Tools Chatbot"

model = ChatGroq(model="llama-3.3-70b-versatile")

# tools
search_tool = DuckDuckGoSearchRun()

# SQLite database connection
sqlite_conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)         # as we are working on multiple threads but by defauly sqlite checks / doesnt allow to work on multiple thread

# sqlite connection setup
checkpoint = SqliteSaver(sqlite_conn)

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
        perform basic arithmetic calculation on two numbers.
        supported operations: add, sub, mul, div
    """
    try:
        if operation =="add":
            result = first_num + second_num
        elif operation =="sub":
            result = first_num - second_num
        elif operation =="mul":
            result = first_num * second_num
        elif operation =="div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result
        }
    except Exception as e:
        return {"error": str(e)}
    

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

# tool list
tools = [get_stock_price, search_tool, calculator]

# make the model tool aware
model_with_tools = model.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# graph nodes
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call"""
    messages = state['messages']
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)              # must be "tools"

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile()

def retrieve_all_threads():
    all_threads = set()
    for point in checkpoint.list(None):
        threads = (point.config['configurable']['thread_id'])
        all_threads.add(threads)
    return list(all_threads)