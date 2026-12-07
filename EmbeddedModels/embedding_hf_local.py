import os

from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    cache_folder=os.path.expanduser("~/Downloads/hf_models"),
)

text = "NewDelhi is the capital of India."

documents = [
    "The Rajputs are a prominent warrior class in India, known for their valor and chivalry.",
    "They have a rich history and have played a significant role in the defense of      their kingdoms.",]

vectors = embedding_model.embed_documents(documents)
print(len(vectors))
print(vectors)
