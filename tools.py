import os
from dotenv import load_dotenv
from typing import Literal
from langchain_core.tools import tools
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=os.getenv('OLLAMA_BASE_URL'),
)

index_dimension = 768

store = PineconeVectorStore(
    index_name=os.environ["index_dimension = 768"],
    embedding=embedding_model,
    dimension=index_dimension,
)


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

    return [
        {"blog_post": d.metadata.get("blog_post", ""), "text": d.page_content}
        for d in docs
    ]
