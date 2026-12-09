import os
import requests
import json

# --- بخش ۱: تصمیم‌گیری با Gemini Decisions API ---
def get_decision(text_to_analyze):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    url = "https://generativelanguage.googleapis.com/v1beta/decisions"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json"
    }
    
    # یک سوال بله/خیر (bool) از Gemini می‌پرسیم
    payload = {
        "model": "gemini-decision-1",
        "input": text_to_analyze,
        "questions": {
            "needs_response": {
                "type": "bool",
                "instructions": "Does this text require a generated response?"
            }
        }
    }
    
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    result = response.json()
    
    # استخراج پاسخ و اطمینان (confidence)
    decision_data = result.get("answers", {}).get("needs_response", {})
    return decision_data.get("bool", False), decision_data.get("confidence", 0.0)


# --- بخش ۲: تولید محتوا با Groq ---
def generate_content(prompt):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set.")

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }
    
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    result = response.json()
    
    return result["choices"][0]["message"]["content"]


# --- بخش ۳: منطق اصلی برنامه ---
if __name__ == "__main__":
    # این متن می‌تواند از هر جایی (مثلاً یک Issue جدید) خوانده شود
    sample_text = "سلام، من یک مشکل در نصب پکیج دارم. لطفاً راهنمایی کنید."
    print(f"Analyzing text: {sample_text}")
    
    # تصمیم‌گیری با Gemini
    needs_response, confidence = get_decision(sample_text)
    print(f"Gemini Decision: needs_response={needs_response}, confidence={confidence}")
    
    # اگر Gemini تشخیص داد که نیاز به پاسخ است، با Groq پاسخ تولید کن
    if needs_response and confidence > 0.7:  # آستانه اطمینان
        print("Generating response with Groq...")
        generated_response = generate_content(
            f"Provide a helpful response to this user query: {sample_text}"
        )
        print("\n--- Generated Response ---")
        print(generated_response)
    else:
        print("No response generated based on decision.")
