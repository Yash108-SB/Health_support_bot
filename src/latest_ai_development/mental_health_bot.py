from crewai import Agent, Task, Crew
from crewai.tools import tool
import os
import os
import certifi
from dotenv import load_dotenv

load_dotenv("C:/Users/yashb/Desktop/crew_ai/latest_ai_development/src/latest_ai_development/.env")


os.environ["SSL_CERT_FILE"] = certifi.where()



from crewai import Agent, LLM

llm = LLM(model="gpt-4.1-mini")  # Explicitly set the model
mood_analyzer = Agent(
    role="Mood Analyzer",
    goal="Understand the user's emotional state from their text",
    backstory="You're an expert in emotional analysis and sentiment detection.",
    llm=llm,
    allow_delegation=False,
    verbose=True
)
companion = Agent(
    role="Companion",
    goal="Provide empathetic, comforting, and supportive messages",
    backstory="You're a friendly emotional support companion trained to respond kindly to users.",
    llm=llm,
    allow_delegation=False,
    verbose=True
)
recommender = Agent(
    role="Self-Care Recommender",
    goal="Suggest simple, effective mental wellness or self-care activities",
    backstory="You're trained in mindfulness, wellness, and therapy techniques to recommend actions for mental well-being.",
    llm=llm,
    allow_delegation=False,
    verbose=True
)

def get_user_input():
    return input("How are you feeling today?\n")

user_text = get_user_input()

# Task 1: Analyze Mood
task1 = Task(
    description=f"Analyze the user's emotional tone from this input: '{user_text}'",
    expected_output="A clear label of the user's mood (e.g., happy, anxious, sad, overwhelmed) with reasoning.",
    agent=mood_analyzer
)

# Task 2: Companion Empathy
task2 = Task(
    description="Respond to the user with kindness and understanding based on their mood.",
    expected_output="One short paragraph expressing empathy and emotional support.",
    agent=companion
)

# Task 3: Recommend Activities
task3 = Task(
    description="Suggest 2-3 wellness or self-care activities based on the detected mood.",
    expected_output="List of helpful, non-judgmental mental wellness activities.",
    agent=recommender
)

crew = Crew(
    agents=[mood_analyzer, companion, recommender],
    tasks=[task1, task2, task3],
    verbose=True
)

result = crew.kickoff()
print("\n=== Final Output ===")
print(result)
