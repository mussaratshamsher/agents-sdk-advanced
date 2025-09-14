
import os
from dotenv import load_dotenv
from agents import AsyncOpenAI, OpenAIChatCompletionsModel, Agent, Runner, RunConfig, ModelSettings, function_tool, enable_verbose_stdout_logging, set_tracing_disabled
# from agents.tool import function_tool
import asyncio

set_tracing_disabled(True)
# enable_verbose_stdout_logging()
load_dotenv()

# Setup Groq model
API_KEY = os.getenv("GROQ_API_KEY")
BASE_URL = os.getenv("GROQ_BASSE_URL")
external_client = AsyncOpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)
model = OpenAIChatCompletionsModel(
    model="llama-3.3-70b-versatile", 
    openai_client=external_client
)

@function_tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b
#original agent
assistant = Agent(
    name="Essay Writer", model=model,
    instructions="You are helpul assisstant that answers users prompts.",
    tools=[add],
    model_settings=ModelSettings(
        tool_choice="auto",
        max_retries=1,
    )
)
# clone agent
clone_agent = assistant.clone(
    name="Logic Generator",
    instructions="You are a logic generator that answers users prompts.",
    model_settings=ModelSettings(
        temperature=0.0,)
)

async def main():

    user_input = input("write your question:")
    result = await Runner.run(assistant, user_input, max_turns=2)
    print(result.final_output)
    
    # clone Runner
    result = await Runner.run(clone_agent, user_input, max_turns=2)
    print(result.final_output)
    

asyncio.run(main())





