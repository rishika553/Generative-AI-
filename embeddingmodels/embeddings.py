from langchain_huggingface import HuggingFaceEmbeddings
from torch import embedding
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
texts =[
    "Hello this Rishika",
    "Hello your name is youtube ",
    "And you all are very beautiful"
]
vector = embeddings.embed_documents(texts)
print(vector)