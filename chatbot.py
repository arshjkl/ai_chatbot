from prompt_memory import PromptMemory
from embedding_memory import EmbeddingMemory
from llm_engine import generate_reply
def main():
    print("hybrid memory chatbot(no LLM for now)")
    print("type 'exit' to quit\n")

    short_memory = PromptMemory(max_length=6)
    long_memory = EmbeddingMemory()

    while True:
        user_input = input ("you:").strip()

        if user_input.lower() == 'exit':
            print("goodbye!")
            break

        short_memory.add("user", user_input)
        fact = f"User info: {user_input}"
        long_memory.add(fact)
        
        retrieved = long_memory.retrieve(user_input,k = 2)
        context = "\n".join(retrieved) if retrieved else "No relevant information found."
        prompt = f"""
        You are a helpful assistant.

        Relevant memory:
        {context}

        Recent conversation:
        {" ".join(short_memory.get_memory()[-4:])}

        User input: {user_input}

        Answer clearly and concisely.
        """
        response = generate_reply(prompt)
        print(f"bot: {response}\n")
        short_memory.add("Assistant", response)
if __name__ == "__main__":    
    main()

       