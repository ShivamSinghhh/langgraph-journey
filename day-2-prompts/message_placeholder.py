from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

load_dotenv()
model = ChatOpenAI(model="gpt-4o-mini")



# Chat template
chat_template = ChatPromptTemplate([
    ("system", "you are are a helpful customer support agent."),
    MessagesPlaceholder(variable_name="chat_history"),
    ('human', "{user_query}")

])


# load chat history
chat_history = []
with open('chat_history.txt') as f : 
    lines = f.readlines()
    chat_history.extend(lines)

print("chat history : ", chat_history)




# create prompt
prompt = chat_template.invoke({'chat_history' : chat_history, 'user_query' : "Where is my refund?"})
print('prompt : ', prompt)
result = model.invoke(prompt)

print("**************************** \n\n")
print('result : ', result.content)