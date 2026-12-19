# Streaming responses from an agent.
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

from config import MODEL

load_dotenv()


@tool
def get_time(city: str) -> str:
    """Get the current time in a city."""
    return f"It is 10:30 AM in {city}."


agent = create_agent(model=MODEL, tools=[get_time])

# stream_mode="updates" gives one update after each step (model step, tool step)
print("--- Step by step updates ---")
for update in agent.stream(
    {"messages": [{"role": "user", "content": "What time is it in Cairo?"}]},
    stream_mode="updates",
):
    for step_name, step_data in update.items():
        print(f"[{step_name}]", step_data["messages"][-1].content or "(tool call)")

# stream_mode="messages" gives the tokens as they are generated
print("\n--- Token by token ---")
for token, metadata in agent.stream(
    {"messages": [{"role": "user", "content": "What time is it in Dubai?"}]},
    stream_mode="messages",
):
    if token.content:
        print(token.content, end="", flush=True)
print()
