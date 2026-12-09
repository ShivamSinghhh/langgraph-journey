from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()

model = ChatAnthropic(model = "claude-3-5-sonnet-20241022")

result = model.invoke ("write a 5 lion poem on Rajputs!")

print(result)