# Context: means give extra information to your agent so that tools and hooks take extra data and llm /agent runs do consistency, and in every run attach specific data.

#There are two classes of context
# 1. Local context: it is just for code not sent to LLM like 
# name, id, dependencies, helper function, it will run through RunContextWrapper to the tools
# Suppose you have coustomer support agent which have all customers data in database and the agent task is for support customers by finding their name, and plans and other things so local context will find information in database and only give response to llm just show 
# what required and it wrappe all data base information e.g:
#customer asked about thier plans and some other information so llm just call tool which have required information and then response like
# the username is Jahan and she is on premium plan. 
#(llm will not share sensitive data like passwords email etc)
#LLm Context: 

from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool, RunContextWrapper
from dataclasses import dataclass
import asyncio
import os 
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "gemini-2.0-flash" 
GEMINI_API_KEY= os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
        api_key = GEMINI_API_KEY,
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/" 
    )

model = OpenAIChatCompletionsModel(
        model = MODEL_NAME,
        openai_client=external_client, 
    )

# making context object: which is just for python backend not for sending to LLM
@dataclass
class UserInfo:
    name: str
    id: int
    email:str

@function_tool
def fetch_username(wrapper: RunContextWrapper[UserInfo]) -> str:
    """Fetch the name of the user and their id"""
    return f"The user {wrapper.context.name}'s id is {wrapper.context.id}"

async def main():
    user_info = UserInfo(name="Jahan", id=123, email="fazi@gmail.com")

    agent = Agent[UserInfo](
        name= "User Information",
        tools=[fetch_username],
        model=model
    )

    result = await Runner.run(starting_agent=agent, input="What is the name of user name", context= user_info) #this is local context
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())