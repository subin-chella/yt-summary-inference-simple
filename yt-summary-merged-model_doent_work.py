from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import torch
import prompt

model_id = "prakash-mani/youtube_summary_merged"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_id)
print("Tokenizer model_max_length:", tokenizer.model_max_length)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",   
    torch_dtype=torch.float32   # Uses best precision
)

text = prompt.YT_SUMMARY_PROMPT
# print(text)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
print(len(inputs["input_ids"][0]))
# Generate summary

streamer = TextStreamer(
    tokenizer, 
    skip_prompt=True,          # don’t print your input text again
    skip_special_tokens=True   # hide special tokens like <s>, </s>
)

_ = model.generate(
    **inputs,
    max_new_tokens=500,
    do_sample=True,
    temperature=1,
    top_p=1,
    streamer=streamer  
)