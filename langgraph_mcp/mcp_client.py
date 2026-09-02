from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_mcp_adapters.client import MultiServerMCPClient

import asyncio

import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "Asyncio Tools Chatbot"

model = ChatGroq(model="llama-3.3-70b-versatile")

client = MultiServerMCPClient(
    { 
        # local MCP server
        "arith": {
            "transport": "stdio",
            "command": "python",
            "args": [r"C:\Users\VinayakKanchan\OneDrive - Celebal Technologies Private Limited\Desktop\Programming\Language\GenAI\LangGraph\langgraph_mcp\server.py"]
        },
        # remote MCP server
        "expense": {
            "transport": "streamable_http",
            "url": ""
        }
    }
)



class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

async def build_graph():

    tools = await client.get_tools()

    model_with_tools = model.bind_tools(tools)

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
    chatbot = await build_graph()

    response = await chatbot.ainvoke({"messages": [HumanMessage(content="Find the multiplication of 132354 and 23 and give answer like a cricket commentator.")]})
    print(response['messages'][-1].content)

if __name__ == "__main__":
    asyncio.run(main())