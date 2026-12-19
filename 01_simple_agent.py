# Simple AI agent: a model + one tool.
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

# Load OPENAI_API_KEY from the .env file
from config import MODEL

load_dotenv()


# A tool is just a python function with a docstring. The model reads the docstring.
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # Fake data, so we do not need a weather API
    return f"It is always sunny in {city}!"


# Build the agent: model name + list of tools + system prompt
agent = create_agent(
    model=MODEL,
    tools=[get_weather],
    system_prompt="You are a helpful assistant.",
)

# Run the agent. The input is a list of messages.
result = agent.invoke({"messages": [{"role": "user", "content": "What is the weather in Cairo?"}]})

# The last message is the final answer
print(result["messages"][-1].content)
