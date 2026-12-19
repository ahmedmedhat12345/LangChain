# All model names live here. If Groq removes a model, change it in this file only.
# Run `python list_models.py` to see which model names your account can use.
MODEL = "groq:openai/gpt-oss-120b"        # main model (supports tools)
SMALL_MODEL = "groq:openai/gpt-oss-20b"   # cheaper and faster model
BIG_MODEL = "groq:openai/gpt-oss-120b"    # stronger model
VISION_MODEL = "groq:qwen/qwen3.8-27b"    # model that can read images (05_multimodal.py)
