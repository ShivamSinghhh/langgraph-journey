from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small", chunk_size= 20,dimensions = 32)

result = embedding_model.embed_query("What's the capital of Bihar?")
print(result)