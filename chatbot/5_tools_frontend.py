"""
    Streamlit Notes:
    Streamlit has a nature which executes the complete script from start to end after every input message
    st.session_state -> dict -> which does not resets after every input means does not execute the complete code 
    st.write_stream() -> for generating streaming response
    Added LangSmith observability and also thread based traces
    Added tools capability in the chatbot
"""

import streamlit as st
from langgraph_tools_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage
import uuid

# ************************************ utility functions ************************************
def generate_unique_id():
    return uuid.uuid4()

def reset():
    thread_id = generate_unique_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    return chatbot.get_state(config={'configurable': {'thread_id': thread_id}}).values.get('messages', [])


# ************************************ Session Setup **************************************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_unique_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])

# ************************************** Sidebar UI ************************************************
st.sidebar.title('Langgraph Chatbot')

if st.sidebar.button("New Chat"):
    reset()

st.sidebar.header("My Conversations")

temp_messages = []
for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        conversation_messages = load_conversation(thread_id)

        for msg in conversation_messages:
            role = 'user' if(isinstance(msg, HumanMessage)) else 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})
        st.session_state['message_history'] = temp_messages

# ************************************* Main UI *************************************************
user_input = st.chat_input("Type here: ")

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

CONFIG = {
            'configurable': {
                'thread_id': st.session_state['thread_id']
            },
            'metadata': {
                'thread_id': st.session_state['thread_id']          # logs for each unique thread id
            },
            'run_name': 'chat_turn'
        }

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    with st.chat_message('ai'):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state['message_history'].append({'role': 'ai', 'content': ai_message})

