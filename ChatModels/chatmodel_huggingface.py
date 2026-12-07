from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="HuggingFaceTB/SmolLM3-3B", task="text-generation")
model = ChatHuggingFace(llm = llm)

result = model.invoke("Write a 5 line poem on Rajputs!")

print(result)
