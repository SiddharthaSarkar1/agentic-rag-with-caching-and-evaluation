import os
import json
import redis
from dotenv import load_dotenv

load_dotenv()

# Initialize redis cache
redis_client = redis.from_url(os.environ["REDIS_URL"], decode_responses=True)

# Get your question from DB
def standard_cache_get(question):
    raw = redis_client.get(question)
    return json.loads(raw) if raw else None


# Set your question or Store in Redis
def standard_cache_set(question, value):
    redis_client.set(question, json.dumps(value))