from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()
model = ChatOpenAI(model ="gpt-4o-mini")

messages = [
    SystemMessage(content = "you are a helpful assistacnt."),
    HumanMessage(content = "Tell me about LangChain?")
]

result = model.invoke(messages)
messages.append(AIMessage(result.content))
print("messages : ", messages)

