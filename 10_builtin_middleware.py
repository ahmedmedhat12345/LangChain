# Built-in middleware examples: summarization and call limits.
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from config import MODEL

load_dotenv()

agent = create_agent(
    model=MODEL,
    middleware=[
        # When the chat gets long, old messages are summarized to save tokens
        SummarizationMiddleware(
            model=MODEL,
            trigger=("messages", 6),  # start summarizing after 6 messages
            keep=("messages", 2),     # keep the last 2 messages as they are
        ),
        # Safety: stop the agent if it calls the model too many times in one run
        ModelCallLimitMiddleware(run_limit=5),
    ],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "long-chat"}}

for text in ["My name is Ahmed.", "I like Python.", "I live in Cairo.", "I study AI.", "What do you know about me?"]:
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config=config)
    print(f"User: {text}\nAI: {result['messages'][-1].content}\n")
