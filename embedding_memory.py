from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class EmbeddingMemory:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.texts = []
        self.dim = None  

    def should_store(self, text):
        return (
            isinstance(text, str)
            and len(text.split()) > 5
            and not text.lower().startswith(("hi", "hello", "thanks", "bye"))
        )

    def add(self, text):
        if not self.should_store(text):
            return

        embedding = self.model.encode(text, convert_to_numpy=True)

        
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)

        embedding = embedding.astype("float32")

        
        if self.index is None:
            self.dim = embedding.shape[1]
            self.index = faiss.IndexFlatL2(self.dim)

        
        if embedding.shape[1] != self.dim:
            print(" Skipping embedding with mismatched dimension")
            return

        self.index.add(embedding)
        self.texts.append(text)

    def retrieve(self, query, k=3):
        if self.index is None:
            return []

        query_vec = self.model.encode(query, convert_to_numpy=True)

        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        query_vec = query_vec.astype("float32")

        if query_vec.shape[1] != self.dim:
            return []

        _, indices = self.index.search(query_vec, k)

        return [self.texts[i] for i in indices[0] if i < len(self.texts)]