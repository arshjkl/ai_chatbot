from collections import deque

class PromptMemory:
    def __init__(self, max_length=6):
        self.memory = deque(maxlen=max_length)

    def add(self,role, prompt):
        self.memory.append(f"{role}: {prompt}")

    def get_memory(self):
        return list(self.memory)