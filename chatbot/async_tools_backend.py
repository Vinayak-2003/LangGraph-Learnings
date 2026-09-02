from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_community.tools import DuckDuckGoSearchRun
import asyncio

import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "Asyncio Tools Chatbot"

model = ChatGroq(model="llama-3.3-70b-versatile")

# tools
search_tool = DuckDuckGoSearchRun()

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
    
# tool list
tools = [search_tool, calculator]

# make the model tool aware
model_with_tools = model.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def build_graph():

    async def chat_node(state: ChatState):
        """LLM node that may answer or request a tool call"""
        messages = state['messages']
        response = await model_with_tools.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)              # must be "tools"

    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    chatbot = graph.compile()

    return chatbot

async def main():
    chatbot = build_graph()

    response = await chatbot.ainvoke({"messages": [HumanMessage(content="Find the multiplication of 132354 and 23 and give answer like a cricket commentator.")]})
    print(response['messages'][-1].content)

if __name__ == "__main__":
    asyncio.run(main())