from langchain_openai import OpenAI
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import ToolMessage
import asyncio
import json
import os

load_dotenv()

SERVERS = {
    "Simple calculator": 
    {
    "transport":"stdio",
      "command": "/opt/homebrew/bin/uv",
      "args": [
        "run",
        "--directory",
        "/Users/abhranilpal/Documents/MCP/Local_server/demo_servers",
        "fastmcp",
        "run",
        "/Users/abhranilpal/Documents/MCP/Local_server/demo_servers/src/demo_servers/simple_calculator.py"
      ]
    },
    "Expense-tracker":
    {
        "transport":"streamable_http",
        "url":"https://ai-nil-pal.fastmcp.app/mcp",
        "headers":{"Authorization": f"Bearer {os.environ['FASTMCP_API_KEY']}"}
    }
    
}


async def main():
    #creates a client which can manage MCP servers(connection not yet done)
    client = MultiServerMCPClient(SERVERS)

    #runs the server python program -- client asks for tools
    tools = await client.get_tools()
    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool

    #named_tools contain all the tools that the server has

    #set a prompt
    prompt = input("Please enter the question:")


    #create llm object
    llm = ChatOpenAI(model = 'gpt-5.6',reasoning_effort = "none")
    #llm reads what all tools it has access to
    llm_with_tools = llm.bind_tools(tools)


    #if the response of the LLM is a tool
    #llm returns which tool to use for this prompt and with what args 
    response = await llm_with_tools.ainvoke(prompt)
    
    #catering for the case where LLM may respond with an answer instead of a tool
    if not response.tool_calls:
        print(response.content)
        return

    tool_messages = []
    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]
        
        #using the llm's decision on what tool to call - ask the app to call the tool
        tool_result  = await named_tools[tool_name].ainvoke(tool_args)
        #adds the result returned by the tool to the conversation
        tool_messages.append(ToolMessage(tool_call_id = tool_id,content=json.dumps(tool_result)))

        #pass the answer to LLM along with the prompt and the tool the LLM had decided
        # to asnwer in human readable format
        llm_response = await llm_with_tools.ainvoke([prompt, response, *tool_messages])
        print(llm_response.content)

if __name__ == "__main__":
    asyncio.run(main()) 