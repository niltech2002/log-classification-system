from dotenv import load_dotenv
from groq import Groq
import os
import re

# Load environment variables from .env
load_dotenv()

# Read the API key from the environment
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in environment variables. Please check your .env file.")

# Pass the API key to Groq
groq = Groq(api_key=api_key)

def classify_with_llm(log_msg):
    """
    Classify the log message using an LLM into one of:
    - Workflow Error
    - Deprecation Warning
    - Unclassified (if it doesn't fit)

    Output format: <category>YourCategory</category>
    """
    prompt = f'''Classify the log message into one of these categories: 
    (1) Workflow Error, (2) Deprecation Warning.
    If you can't figure out a category, use "Unclassified".
    Put the category inside <category> </category> tags. 
    Log message: {log_msg}'''

    chat_completion = groq.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="deepseek-r1-distill-llama-70b",  # You can swap this if needed
        temperature=0.5
    )
    content = chat_completion.choices[0].message.content
    match = re.search(r'<category>(.*?)</category>', content, flags=re.DOTALL)
    return match.group(1).strip() if match else "Unclassified"

if __name__ == "__main__":
    print(classify_with_llm(
        "Case escalation for ticket ID 7324 failed because the assigned support agent is no longer active."))
    print(classify_with_llm(
        "The 'ReportGenerator' module will be retired in version 4.0. Please migrate to the 'AdvancedAnalyticsSuite' by Dec 2025"))
    print(classify_with_llm("System reboot initiated by user 12345."))
