import os
from dotenv import load_dotenv
from typing import Literal
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
import cohere

load_dotenv()

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=os.getenv("OLLAMA_BASE_URL"),
)

index_dimension = 768

store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embedding_model,
)

cohere_client = cohere.Client(os.environ["COHERE_API_KEY"])

@tool
def retrieve_relevant_document(
    query: str,
    blog_post: Literal["harness-engineering", "diffusion-models"] | None = None,
):
    """
    Semantic search over the two posts.

    Pass `blog_post` to search inside one blog post: leave it empty to search both
    """
    if blog_post:
        docs = store.similarity_search(query, k=5, filter={"blog_post": blog_post})
    else:
        docs = store.similarity_search(query, k=5)

    reranked = cohere_client.rerank(
        model="rerank-v3.5",
        query=query,
        documents=[d.page_content for d in docs],
        top_n=5,
    )

    return [
        {
            "blog_post": docs[result.index].metadata.get("blog_post", ""),
            "text": docs[result.index].page_content,
        }
        for result in reranked.results
    ]
