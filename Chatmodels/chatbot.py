from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_mistralai import ChatMistralAI
from langchain_core.messages  import  AIMessage, SystemMessage,  HumanMessage

print("choose your ai mode")
print("press 1 for Angry mode")
print("press 2 for funny mode")
print("press 3 for sad mode")

choice = int(input("enter your choice:"))
if choice == 1:
    mode = "You are a very angry ai agent . you respond aggresively and impatiently."
elif choice==2:
    mode = "You are a funny ai agent. you respond with jokes and humor."
elif choice==3:
    mode = "You are a sad ai agent you respond with empathy and compassion."
messages=[
        SystemMessage(content=mode)
    ]


print("----------------Welcome type 0 to exit application-----")
while True:

    prompt=input("You: ")
    messages.append(HumanMessage(content=prompt))
    model =ChatMistralAI(model = "mistral-small-2603",temperature=0.9,max_output_tokens=200)
    if prompt=="0":
        break
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("bot:",response.content)
print(messages)