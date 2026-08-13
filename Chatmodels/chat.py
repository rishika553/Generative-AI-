from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_mistralai import ChatMistralAI




model =ChatMistralAI(model = "mistral-small-2603",temperature=0.9,max_output_tokens=200)
response = model.invoke("write a poem on ai  ")

print(response.content)

