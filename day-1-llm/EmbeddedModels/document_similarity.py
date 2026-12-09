from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers.",
]

query = "Tell me about the best captain of indian cricket team?"

embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small")

document_embeddings = embedding_model.embed_documents(documents)
query_embedding = embedding_model.embed_query(query)

similarity_scores = cosine_similarity([query_embedding], document_embeddings)[0]
print("Similarity Scores:", similarity_scores)
print(list(enumerate(similarity_scores)))
index, score = max(enumerate(similarity_scores), key=lambda x: x[1])
print(f"Most Similar Document Index: {index}, Score: {score} and the content is {documents[index]}")
  