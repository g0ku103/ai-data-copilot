import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from openai import RateLimitError


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = None
if api_key:
    client = OpenAI(api_key=api_key)


def dataframe_context(df):
    summary = []

    summary.append(f"The dataset has {df.shape[0]} rows and {df.shape[1]} columns.")
    summary.append(f"Column names: {list(df.columns)}")

    summary.append("\nMissing values:")
    summary.append(str(df.isna().sum()))

    summary.append("\nBasic statistics:")
    summary.append(str(df.describe().to_string()))

    summary.append("\nSample data:")
    summary.append(str(df.head(5).to_string()))

    return "\n".join(summary)


def ask_llm(question: str, df):

    # If no API key → disable safely
    if client is None:
        return "⚠️ AI disabled (no API key configured)."

    try:
        context = dataframe_context(df)

        prompt = f"""
You are a helpful data analyst.

Dataset summary:
{context}

User question:
{question}

Answer clearly and concisely.
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )

        return response.choices[0].message.content

    except RateLimitError:
        return "⚠️ Demo mode: AI disabled (no credits)."

    except Exception as e:
        return f"⚠️ AI service temporarily unavailable.\n\nError: {str(e)}"