from graph import graph

config = {"configurable": {"thread_id": "user_001"}}

result = graph.invoke(
    {
        "question": "What is harness optimization",
    },
    config=config
)

print("Final Result:", result)