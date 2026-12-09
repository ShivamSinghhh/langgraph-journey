from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model = "gpt-4o-mini", temperature=0.5, max_completion_tokens=100 )

result = model.invoke("Write a 5 line poem on Rajputs!")

print(result.content)
