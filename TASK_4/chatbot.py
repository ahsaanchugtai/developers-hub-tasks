import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, AuthenticationError, RateLimitError, OpenAIError

# Load API key
current_env = Path("/Users/tayyabraza/Desktop/DEVELOPERS_HUB/TASK_4/.env")
backup_env = Path("/Users/tayyabraza/Desktop/DEVELOPERS_HUB/Task_2/.env")
if current_env.exists():
    env_path = current_env
elif backup_env.exists():
    env_path = backup_env
else:
    raise FileNotFoundError(
        f"Missing .env file. Create one at {current_env} or {backup_env} with GROQ_API_KEY=."
    )
load_dotenv(dotenv_path=env_path, override=True)
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env. Please add GROQ_API_KEY=your_key_here")
if api_key.strip().startswith("your_") or api_key.strip() == "your_key_here":
    raise ValueError(
        "The GROQ_API_KEY in .env is still a placeholder. Replace it with your actual Groq API key "
        "from https://console.groq.com/keys"
    )
client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

def health_chatbot(user_input):
    prompt = f"""
    You are a helpful and friendly medical assistant.

    Rules:
    - Give general health information only
    - Do NOT give prescriptions
    - Do NOT diagnose diseases
    - Suggest consulting a doctor for serious issues
    - Keep answers simple and easy

    User question: {user_input}
    """

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",  # Updated Groq model
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        return response.choices[0].message.content

    except RateLimitError:
        return (
            "Rate limit exceeded or quota is used up. Please check your Groq billing/usage "
            "at https://console.groq.com/ and try again later."
        )
    except AuthenticationError:
        return (
            "Authentication failed. Your GROQ_API_KEY is invalid or revoked. "
            "Update the key in your .env file and rerun the script."
        )
    except OpenAIError as e:
        return f"Groq API error: {e}"
    except Exception as e:
        return f"Unexpected error: {e}"


# Chat loop
while True:
    user = input("\nAsk your health question (or type exit): ")

    if user.lower() == "exit":
        break

    reply = health_chatbot(user)
    print("\nBot:", reply)