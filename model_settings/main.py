
import os
from dotenv import load_dotenv
from agents import AsyncOpenAI, OpenAIChatCompletionsModel, Agent, Runner, RunConfig, ModelSettings, function_tool, set_tracing_disabled
#  enable_verbose_stdout_logging,
from agents.tool import function_tool
import asyncio

# Disable tracing and enable verbose stdout for debugging
set_tracing_disabled(True)
# enable_verbose_stdout_logging()
load_dotenv()

# Setup Gemini model
API_KEY = os.getenv("GEMINI_API_KEY")
external_client = AsyncOpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
model = OpenAIChatCompletionsModel(
    model="gemini-1.5-flash-latest",  # Corrected to a valid model name
    openai_client=external_client
)

# @function_tool
# def age_check(age: int) -> str:
#     "if age is less than 18, return 'young', else return 'adult'"
#     return "{age} years old is young" if age < 15 else "{age} is an adult"
# @function_tool
# def sum_num(a: int, b: int):
#     "returns the sum of two numbers"
#     return a + b

assistant = Agent(
    name="Story Writer", model=model,
    instructions="You are helpul assisstant that answers users prompts and if needed you use tools to answer properly.",
    # tools=[age_check, sum_num],
    model_settings=ModelSettings(
        temperature=2,
        # max_tokens=80,
        # top_p=0.95,
        # tool_choice="auto",  # Use 'auto' to let the model choose the tool
        # reset_tool_choice=False,
        # tool_use_behavior=StopAtTools(
        #     stop_at_tools=["age_check"],  # Specify the tools to use
        # ), 
        # parallel_tool_calls=True,  # Allow parallel tool calls
        #  Use 'selective' to allow the model to choose when to use tools
        # tool_choice="age_check",  
        # tool_choice="sum_num", 
        # reset_tool_choice=True, 
        # response_format="json_context",
    )
)

prompt = input("Enter Prompt:")
# result = Runner.run_sync(assistant, prompt, max_turns=3)
result = Runner.run_sync(assistant, prompt)

print(result.final_output)
print(result.tool_names)

