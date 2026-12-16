"""Expense Tracker: a Streamlit chat UI over the MCP servers used in client_1.py.

Run from the project root with:
    uv run streamlit run src/mcp_client/app.py
"""

import asyncio
import json
import os
import threading
from datetime import date

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

load_dotenv()

SERVERS = {
    "Expense-tracker": {
        "transport": "streamable_http",
        "url": "https://ai-nil-pal.fastmcp.app/mcp",
        "headers": {"Authorization": f"Bearer {os.environ['FASTMCP_API_KEY']}"},
    },
}

# The calculator is a local file, so it is left out when the app is deployed
CALCULATOR_PROJECT = "/Users/abhranilpal/Documents/MCP/Local_server/demo_servers"
CALCULATOR_FILE = f"{CALCULATOR_PROJECT}/src/demo_servers/simple_calculator.py"
if os.path.exists(CALCULATOR_FILE):
    SERVERS["Simple calculator"] = {
        "transport": "stdio",
        "command": "/opt/homebrew/bin/uv",
        "args": ["run", "--directory", CALCULATOR_PROJECT, "fastmcp", "run", CALCULATOR_FILE],
    }

# Stops a confused model from calling tools forever
MAX_TOOL_ROUNDS = 10


@st.cache_resource
def get_event_loop():
    """One long-lived event loop, because Streamlit reruns this script on every
    interaction and the async OpenAI client can't be reused across loops."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def run_async(coroutine):
    return asyncio.run_coroutine_threadsafe(coroutine, get_event_loop()).result()


@st.cache_resource(show_spinner="Connecting to MCP servers...")
def load_tools():
    """Ask every MCP server for its tools (once, then cached)."""
    return run_async(MultiServerMCPClient(SERVERS).get_tools())


async def call_tool(named_tools, tool_call):
    """Run one tool. Errors go back to the LLM so it can retry or explain."""
    try:
        result = await named_tools[tool_call["name"]].ainvoke(tool_call["args"])
        content, status = json.dumps(result, default=str), "success"
    except Exception as error:
        content, status = f"Tool failed: {error!r}", "error"
    return ToolMessage(tool_call_id=tool_call["id"], content=content, status=status)


async def answer(messages, tools):
    """Let the LLM call tools until it has a final answer, extending messages."""
    named_tools = {tool.name: tool for tool in tools}
    llm = ChatOpenAI(model="gpt-5.6", reasoning_effort="none")
    llm_with_tools = llm.bind_tools(tools)
    system = SystemMessage(
        f"You are a helpful expense tracking assistant. Today is {date.today():%A, %Y-%m-%d}. "
        "Format replies in Markdown, and never use LaTeX."
    )

    for _ in range(MAX_TOOL_ROUNDS):
        response = await llm_with_tools.ainvoke([system, *messages])
        tool_messages = [await call_tool(named_tools, call) for call in response.tool_calls]
        # Added together: a tool call without its result makes the history invalid
        messages.extend([response, *tool_messages])
        if not response.tool_calls:
            return
    messages.append(AIMessage("I stopped because this needed too many tool calls."))


def render(messages):
    """Draw chat messages, with tool calls in collapsed sections."""
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    for message in messages:
        if isinstance(message, ToolMessage):
            continue
        with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
            if message.text:
                # Unescaped, "$5 and $10" would be rendered as a LaTeX formula
                st.markdown(message.text.replace("$", "\\$"))
            for call in getattr(message, "tool_calls", []):
                result = results[call["id"]]
                icon = "⚠️" if result.status == "error" else "🔧"
                with st.expander(f"{icon} {call['name']}"):
                    st.json(call["args"])
                    st.code(result.content, language="json", wrap_lines=True)


st.set_page_config(page_title="Expense Tracker", page_icon="💰")
st.title("💰 Expense Tracker")

messages = st.session_state.setdefault("messages", [])

try:
    tools = load_tools()
except Exception as error:
    st.error(f"Could not connect to the MCP servers: {error!r}")
    if st.button("Retry"):
        st.rerun()
    st.stop()

with st.sidebar:
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.subheader("Available tools")
    for tool in tools:
        st.markdown(f"- `{tool.name}`")

if not messages:
    st.caption("Ask me to add, list or summarise your expenses.")
render(messages)

if prompt := st.chat_input("Ask about your expenses..."):
    question = HumanMessage(prompt)
    render([question])
    start = len(messages) + 1
    messages.append(question)
    try:
        with st.spinner("Thinking..."):
            run_async(answer(messages, tools))
    except Exception as error:
        st.error(f"Something went wrong: {error}")
    render(messages[start:])
