from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()
model = ChatOpenAI(model="gpt-4o-mini")

chat_history = [SystemMessage(content="You are a helpful assistant.")]

while True:
    user_input = input('You: ')
    chat_history.append(HumanMessage(content=user_input))
    if user_input.lower() == 'exit' or user_input.lower() == 'clear':
        break
    ai = model.invoke(chat_history)
    chat_history.append(AIMessage(content=ai.content))
    print('chat history : ', chat_history)

    