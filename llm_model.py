from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
import os

load_dotenv()

if not os.getenv("NVIDIA_API_KEY"):
    raise ValueError("NVIDIA_API_KEY not found in .env file")

api_key = os.getenv("NVIDIA_API_KEY")

llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    api_key=api_key,
    temperature=1,
    top_p=0.95,
    max_tokens=16384,
)
