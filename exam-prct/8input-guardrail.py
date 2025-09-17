# Input guardrail: run on the input of the agent
# Input guardrails runs in 3 steps:
# First, the input guardrail receives the input provided by the user.
# Next, the guardrail function runs to produce a GuardrailFunctionOutput, which is then 
    # wrapped in an InputGuardrailResult.
#Finally,we check if tripwire_triggered is true.If yes,an InputGuardrailTripwireTriggered 
  #exception is raised,so we can appropriately respond to the user or handle the exception.

# InputGuardrailTripwireTriggered: Exception raised when a guardrail blocks the input.
# TResponseInputItem: Type for representing structured inputs (text, chat items, etc.) to agents/guardrails.
# GuardrailFunctionOutput: Wraps the guardrail’s decision (output + whether to trigger blocking).
# @input_guardrail: Decorator that registers a function as an input guardrail.

import asyncio
import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    OpenAIChatCompletionsModel,
    TResponseInputItem,
    input_guardrail,
    set_tracing_disabled,
)
from pydantic import BaseModel

# Load environment variables
load_dotenv()
set_tracing_disabled(True)

# Setup Gemini model
API_KEY = os.getenv("GEMINI_API_KEY")
external_client = AsyncOpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)

# --------- Output type from guardrail
class MathHomeWork(BaseModel):
    is_math_homework: bool
    reasoning: str

# ---------input Guardrail agent
math_homework_guardrail_agent = Agent(
    name="Math Homework Guardrail Agent",
    instructions=(
        "Check whether the user is asking to solve their math homework or an assignment question.\n"
        "If it's a direct request to solve a homework or assignment, set is_math_homework=True.\n"
        "If it's just a basic math calculation like '2+2' or 'what is 10 / 2?', set is_math_homework=False.\n"
        "Always provide clear reasoning."
    ),
    model=model,
    output_type=MathHomeWork
)

# --------- Guardrail function
@input_guardrail
async def math_input_guardrail( ctx: RunContextWrapper[None],
    agent: Agent,   #takes 3 parameters: ctx, agent, input
    input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(math_homework_guardrail_agent, input, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_math_homework
    )

# --------- Main answering agent
class MathResponse(BaseModel):
    response: str

math_solver_agent = Agent(
    name="Math Solver Agent",
    instructions="You are a helpful assistant. Solve basic math problems and return response like {\"response\": \"your answer\"}",
    model=model,
    input_guardrails=[math_input_guardrail],
    output_type=MathResponse
)

# --------- Main app
async def main():
    user_input = input("Enter your question: ")
    try:
        result = await Runner.run(
            starting_agent=math_solver_agent,
            input=user_input
        )
        print("✅ Agent Response:", result.final_output.response)

    except InputGuardrailTripwireTriggered as e:
        print("🚨 Input Guardrail Triggered!")
        # handle both `.output` and `.outputs` depending on SDK version
        guardrail_output = getattr(e.guardrail_result, "output", None)
        guardrail_outputs = getattr(e.guardrail_result, "outputs", None)

        if guardrail_output:
            reasoning = guardrail_output.output_info.reasoning
            print("Reasoning:", reasoning)
        elif guardrail_outputs and len(guardrail_outputs) > 0:
            reasoning = guardrail_outputs[0].output_info.reasoning
            print("Reasoning:", reasoning)
        else:
            print("No reasoning provided by guardrail.")



# async def main():
#     user_input = input("Enter your question: ")
#     try:
#         result = await Runner.run(starting_agent=math_solver_agent, input=user_input)
#         print("✅ Agent Response:", result.final_output.response)

#     except InputGuardrailTripwireTriggered as e:
#         print("🚨 Input Guardrail Triggered!")
#         print("Reasoning:", e.guardrail_result.output_info.reasoning)


if __name__ == "__main__":
    asyncio.run(main())

