from graph import graph

def main():
    print("Hello from agentic-rag-with-caching!")


if __name__ == "__main__":
    main()

png_bytes = graph.get_graph().draw_mermaid_png(output_file_path="agentic-rag.png")