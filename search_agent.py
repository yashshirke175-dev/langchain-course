import os
from dotenv import load_dotenv
from datetime import datetime

from langchain_core.tools import tool

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

# Load env variables
load_dotenv()

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """Tools that search over internet"""
    print(f"Searching for: {query}")
    return str(tavily.search(query=query))
    raw_results = tavily.search(query=query)
    # Process raw results to extract URLs or relevant information
    formatted_text="here are search results:\n"
    for result in raw_results.get("results", []):
        formatted_text += f"- URL: {result.get('url')}\n  CONTENT: {result.get('content')}\n"
    return formatted_text

llm = ChatOpenAI(temperature=0.1, model="nvidia/nemotron-3-super-120b-a12b:free")
tools = [search]
today = datetime.now().strftime("%b %d, %Y")

# In LangChain 1.2+, create_agent handles the prompt and execution automatically!
agent = create_agent(
    model=llm, 
    tools=tools, 
    system_prompt="You are a helpful assistant.give urls or links that you used to search the answer. well fromated answer use perfect live wheather broadcasting, and you must include sources in answer"
)

query = "What is the weather in Kolhapur?"
print(f"Asking agent: {query}")

# The new API requires us to pass the query inside a "messages" list
response = agent.invoke({
    "messages": [{"role": "user", "content": query}]
})

print("\n--- Final Answer ---")
# The response returns the full conversation history. We just print the content of the very last message!
print(response["messages"][-1].content)