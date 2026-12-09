from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

chat_template = ChatPromptTemplate(
    [
        ('system',"You are a helpful {domain} expert." ),
        ('human', "please explain this {topic} in simple terms?")
    ]
)

prompt = chat_template.invoke({"domain":"cricket", "topic" : "Dusra"})

print('final prompt is : ', prompt)

result = model.invoke(prompt)
print("result : ", result.content)