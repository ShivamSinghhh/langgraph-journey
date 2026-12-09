from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

documents = [
    "The Rajputs are a prominent warrior class in India, known for their valor and chivalry.",
    "They have a rich history and have played a significant role in the defense of their kingdoms.",
    "The Rajputs are known for their distinctive culture, including their traditional attire and customs.",
    "They have a strong sense of honor and loyalty, which is reflected in their code of conduct.",
    "The Rajputs have a long-standing tradition of martial arts and are skilled in various forms of combat."
]

embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small", dimensions = 32)

result = embedding_model.embed_documents(documents)

print(result)