
import os 
import asyncio
from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from agents.run import RunConfig
from dotenv import load_dotenv
from agents.tool import function_tool

load_dotenv()
set_tracing_disabled(True)


MODEL_NAME = "gemini-2.0-flash"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)    

model = OpenAIChatCompletionsModel(
    model=MODEL_NAME,
    openai_client=external_client
)
config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)
# Step 3: Define the Translator Agents
arabic_translator_agent = Agent(
    name="Arabic Translator",
    instructions="You translate the user's message to Arabic. Provide accurate translations and maintain the original meaning."
)
urdu_translator_agent = Agent(
    name="Urdu Translator",
    instructions="You translate the user's message to Urdu. Provide accurate translations and maintain the original meaning."
)

# Step 4: Triage Agent
triage_agent = Agent(
    name="Triage Agent",
    instructions="You determine which agent to use based on the user's request for translation."
    "If multi-language translation is asked by the user then you will give tasks to each relevant agent.",
    tools=[
        arabic_translator_agent.as_tool(
            tool_name="Arabic Translator",
            tool_description="answer's the user's question in Arabic."
        ),
        urdu_translator_agent.as_tool(
            tool_name="Urdu Translator",
            tool_description="answer's the user's question in Urdu."
        )
    ]
)

# Step 5: Runner
async def main():
    user_input = input("Enter Prompt: ")
    result = await Runner.run(triage_agent, user_input, run_config=config)
    print(result.final_output)
    
if __name__ == "__main__":
    asyncio.run(main())
