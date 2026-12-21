import os
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import LocalModel
from deepeval.test_case import LLMTestCase

# Initialize LocalModel pointing to NVIDIA's OpenAI-compatible endpoint
nvidia_model = LocalModel(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    base_url="https://integrate.api.nvidia.com/v1",  
    api_key=os.environ.get("NVIDIA_API_KEY"),
    temperature=0
)

# Pass the model into any DeepEval metric
metric = AnswerRelevancyMetric(model=nvidia_model)

test_case = LLMTestCase(
    input="What is NVIDIA NIM?",
    actual_output="NVIDIA NIM is a set of microservices for deploying AI models."
)

metric.measure(test_case)
print(metric.score, metric.reason)
