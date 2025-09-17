# hook: 
# A hook = “extra function” you attach at a specific point in the agent or run lifecycle.

# RunHooks = SDK base class that defines callback methods you can override.
# These callbacks fire during the lifecycle of a run:
# ->when an agent starts
# ->when an agent ends
# ->when a tool starts
# ->when a tool ends
# ->when a handoff happens (switching between agents)



from agents import Runner, set_tracing_disabled
from my_agent.my_agents import assistant
from my_hooks.my_run_hooks import MyRunHooks


set_tracing_disabled(True)




res = Runner.run_sync(
    assistant,
    input="2*3=?",
    hooks=MyRunHooks()
)

print(res.final_output)