
import time
import ollama

print("Sending image")

start = time.time()

response = ollama.chat(
    model="gemma4:e2b",
    messages=[
        {
            "role": "user",
            "content": "Generate hint as per the cognitive area from this image.",
            "images": ["image.png"]
        }
    ]
)

print(f"Completed in {time.time()-start:.2f}s")
print(response.message.content)