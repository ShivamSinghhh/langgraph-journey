from dotenv import load_dotenv
from langchain_openai import OpenAI

load_dotenv()

llm = OpenAI(model_name="gpt-4o-mini", max_tokens=100, temperature=0.2)

result = llm.invoke("What's the capital of Bihar?")
print(result)
