import os
import json
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.outputs import Generation
from langchain_ollama import OllamaEmbeddings
from langchain_redis import RedisSemanticCache

load_dotenv()

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text", base_url=os.getenv("OLLAMA_BASE_URL")
) #768

cache = RedisSemanticCache(
    embeddings=embedding_model,
    redis_url=os.getenv("REDIS_URL"),
    distance_threshold=0.2,
    name="rag_semantic_cache_2",
    prefix="rag_semantic_cache_2"
)

UNIQUE_STRING = "agent_2"

def semantic_cache_get(question):
    cached_results = cache.lookup(question, UNIQUE_STRING)

    if not cached_results:
        return None

    return json.loads(cached_results[0].text)


def semantic_cache_set(question, value):
    cache.update(question, UNIQUE_STRING, [Generation(text=json.dumps(value))])
    