import os
import json
import math
import redis
from dotenv import load_dotenv

from langchain_ollama import OllamaEmbeddings

load_dotenv()

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text", base_url=os.getenv("OLLAMA_BASE_URL")
) #768

#Initialize redis client
redis_client = redis.from_url(os.environ["REDIS_URL"], decode_responses=True)

THRESHOLD = 0.9
KEYS_SET = "agentic_cache_prefix:"


def semantic_cache_get(question):
    # Step 1: convert new question to a 768 dimension vector
    new_embedding = embedding_model.embed_query(question)
    
    best_match = None
    best_similarity = 0.0
    
    #Step 2: look at each cached entry
    for entry_key in redis_client.smembers(KEYS_SET):
        cached_entry = redis_client.hgetall(entry_key)
        old_embedding = json.loads(cached_entry["embedding"])
        
        #Step 3: cosine similarity between the two number lists
        dot_product = sum(a * b for a, b in zip(new_embedding, old_embedding))
        norm_a = math.sqrt(sum(a*a for a in new_embedding))
        norm_b = math.sqrt(sum(b*b for b in old_embedding))
        similarity = dot_product / (norm_a * norm_b) if norm_a and norm_b else 0.0
        
        # Keep the closest match
        if similarity > best_similarity:
            best_similarity = similarity
            best_match = cached_entry
        
    # Step 4: reuse it if it close enough
    if best_match is not None and best_similarity >= THRESHOLD:
        return json.loads(best_match["value"])
    return None

def semantic_cache_set(question, value):
    key = KEYS_SET + "_".join(question.split(" "))

    redis_client.hset(
        key,
         mapping={
            "question": question,
            "embedding": json.dumps(embedding_model.embed_query(question)),
            "value": json.dumps(value)
        }
    )
    redis_client.sadd(KEYS_SET, key)