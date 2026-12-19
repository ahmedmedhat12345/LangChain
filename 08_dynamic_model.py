# Dynamic model choice: pick a cheap or strong model per call.
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain.chat_models import init_chat_model

from config import SMALL_MODEL, BIG_MODEL

load_dotenv()

small_model = init_chat_model(SMALL_MODEL)  # cheap and fast
big_model = init_chat_model(BIG_MODEL)  # stronger


# This wraps every model call, so we can swap the model before it runs
@wrap_model_call
def choose_model(request: ModelRequest, handler) -> ModelResponse:
    # Simple rule: long conversation = use the big model
    if len(request.state["messages"]) > 4:
        print("[using big model]")
        model = big_model
    else:
        print("[using small model]")
        model = small_model
    return handler(request.override(model=model))


agent = create_agent(model=small_model, middleware=[choose_model])

messages = []
for text in ["Hi!", "Name 3 fruits.", "Now 3 vegetables.", "Which one is your favorite?"]:
    messages.append({"role": "user", "content": text})
    result = agent.invoke({"messages": messages})
    messages = result["messages"]  # keep the history so it grows
    print("Answer:", messages[-1].content, "\n")
