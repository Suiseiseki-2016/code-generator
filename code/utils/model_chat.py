from transformers import AutoTokenizer
from typing import List, Dict, Any
from code.utils.env import env_dict
from openai import OpenAI



def model_chat(messages: List[Dict[str, Any]]) -> str:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=env_dict["API_KEY"],
    )

    completion = client.chat.completions.create(
        extra_headers={
            "HTTP-Referer": "<YOUR_SITE_URL>", # Optional. Site URL for rankings on openrouter.ai.
            "X-Title": "<YOUR_SITE_NAME>", # Optional. Site title for rankings on openrouter.ai.
        },
        extra_body={},
        model="qwen/qwen3-8b",
        messages=messages,
    )

    return completion.choices[0].message.content

def model_chat_prompt(prompt: str, messages: str) -> str:
    return model_chat([{"role": "system", "content": prompt}, {"role": "user", "content": messages}])

if __name__ == "__main__":
    print (model_chat_prompt("You are a helpful assistant.", "What is the capital of France?"))