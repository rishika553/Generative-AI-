from dotenv import load_dotenv
import os

load_dotenv("../.env")

api_key = os.getenv("HUGGINGFACE_API_KEY")

print("API key loaded:", bool(api_key))

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Flash-0731",
    huggingfacehub_api_token=api_key,
    temperature=0.7,
    max_new_tokens=1024,
)

model = ChatHuggingFace(llm=llm)

response = model.invoke("Write a poem on AI.")

print(response.content)