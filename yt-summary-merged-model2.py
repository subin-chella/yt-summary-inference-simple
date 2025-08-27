import prompt
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import torch

model_id = "prakash-mani/youtube_summary_merged"

tokenizer = AutoTokenizer.from_pretrained(model_id)
print("Tokenizer model_max_length:", tokenizer.model_max_length)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto", 
    torch_dtype=torch.float32,  # Uses best precision
)

text = prompt.YT_SUMMARY_PROMPT
inputs = tokenizer(text, return_tensors="pt").to(model.device)
print(len(inputs["input_ids"][0]))
print("###################################################################")
messages = [{"role": "user", "content": text}]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,  # Must add for generation
).removeprefix("<bos>")
# print(text)
from transformers import TextStreamer

_ = model.generate(
    **tokenizer(text, return_tensors="pt").to("cpu"),
    max_new_tokens=1250,
    temperature=1,
    top_p=0.95,
    top_k=64,
    streamer=TextStreamer(tokenizer, skip_prompt=True),
)
