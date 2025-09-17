# Context: means give extra information to your agent so that tools and hooks take extra data and llm /agent runs do consistency, and in every run attach specific data.

# ways of writing context
# 1. context via Input:
#2. Context Via Instruction: it increases cost burden because each time instruction will proceed to llm
    # with user input and also decreases speed
#3. Context via tool-call: Ondemand context: info is passed only when user asks   # Rather than context tool is best to use
    # with tool company info is passed
#4. Retrieval or web Search: matches for specific search and gives only that part in result

#There are two classes of context
# Local context: explanation in LocalContext.py
# LLM Context: sent to the LLM when generates response, it is just in conversation history. it will add in,
#agent instructions, input message, retrivel/web search, when tool exposes
#Suppose you create customer agent which remember user name and id or whole conversation, so you will use LLm Context so that response will be personalized e.g:
# Hey! last time you asked about your subscription plan so .....

from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunContextWrapper, set_tracing_disabled
# RunContextWrapper: To carry context object

from dataclasses import dataclass
import asyncio
import os 
from dotenv import load_dotenv

load_dotenv()
set_tracing_disabled(True)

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

#context object: which will be shown to LLM as apart of instructions (LLM Context)
@dataclass
class UserInfo:
    name: str
    id: int

#Function to dynamically create personalized LLM instructtions 

# What are dynamic instructions?
# Instructions that are not fixed, but generated at runtime using a function.
# Why use them?
# Personalization → tailor responses per user 
# Flexibility → change behavior based on run context (e.g., subscription tier, company info, task type).
# Avoid hardcoding → instead of rewriting instruction text, you generate it dynamically.
# 👉 Think of it as "middleware that injects fresh guidance into the LLM for each run."

# example best fits if you want to give admin rights to specific user 
   # for example if user is admin then allow to delete user or add user etc
   # if user is normal then only allow to view data
   #    
def dynamic_instruction(run_context:RunContextWrapper[UserInfo], agent:Agent) -> str:
    user_info: UserInfo = run_context.context

    #llm see this return instructions and personalized answer acordinglly
    return f"You are assisting {user_info.name}. Always personalized answers for user {user_info.name} ({user_info.id})"

#create context object
async def main():
    user_info = UserInfo(name="Jahan", id=123)

    agent = Agent[UserInfo](
        name= "User Information",
        instructions=dynamic_instruction, #callable function(dynamic instruction)
        model=model,
        )

    result = await Runner.run(starting_agent=agent, input="recommend a book in Historical Fiction", context= user_info) 

    print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())