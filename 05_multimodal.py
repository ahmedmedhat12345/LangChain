# Multimodal input: send text + image to the model.
# Usage: python 05_multimodal.py <image_url_or_local_path>
import base64
import sys
import mimetypes
import urllib.request

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

from config import VISION_MODEL

load_dotenv()

model = init_chat_model(VISION_MODEL)  # vision model

# Take the image from the command line (default is a public example image)
source = sys.argv[1] if len(sys.argv) > 1 else (
    "https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png"
)

# Download the image ourselves (URL) or read it from disk (local file), then send it as base64.
if source.startswith("http"):
    req = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req).read()
else:
    with open(source, "rb") as f:
        data = f.read()
mime = mimetypes.guess_type(source.split("?")[0])[0] or "image/jpeg"
image_url = f"data:{mime};base64,{base64.b64encode(data).decode()}"

# One message with two content blocks: text and image
message = HumanMessage(
    content=[
        {"type": "text", "text": "Describe this image in two sentences."},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]
)

print(model.invoke([message]).content)
