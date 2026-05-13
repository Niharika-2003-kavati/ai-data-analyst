from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_ai(df, user_question):
    sample = df.head(10).to_string()
    stats = df.describe().to_string()
    columns = list(df.columns)
    shape = df.shape

    prompt = f"""
    You are an expert data analyst. Analyze this dataset and answer the question.

    Dataset Info:
    - Shape: {shape[0]} rows × {shape[1]} columns
    - Columns: {columns}

    Sample Data (first 10 rows):
    {sample}

    Statistical Summary:
    {stats}

    User Question: {user_question}

    Give a clear, concise answer in simple English.
    Also suggest 1 follow-up insight the user should explore.
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def get_auto_insights(df):
    sample = df.head(10).to_string()
    stats = df.describe().to_string()
    columns = list(df.columns)

    prompt = f"""
    You are an expert data analyst. Analyze this dataset and give exactly 5 key insights.

    Dataset Info:
    - Columns: {columns}
    - Shape: {df.shape[0]} rows × {df.shape[1]} columns

    Sample Data:
    {sample}

    Statistical Summary:
    {stats}

    Give exactly 5 bullet point insights that are interesting and actionable.
    Keep each insight to 1-2 sentences maximum.
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content