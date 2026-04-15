import os
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
from PIL import Image
import numpy as np
import torch
import h5py

DEFAULT_HDF5 = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--yifengzhu-hf--LIBERO-datasets/snapshots/"
    "f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial/"
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)
hdf5_path = os.environ.get("LIBERO_HDF5", DEFAULT_HDF5)
LORA_PATH = os.environ.get("OPENVLA_LORA_V1", os.path.expanduser("~/openvla-lora-libero"))

with h5py.File(hdf5_path, 'r') as f:
    images = f['data/demo_15/obs/agentview_rgb'][:]

processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
base_model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")
lora_model = PeftModel.from_pretrained(base_model, LORA_PATH)
lora_model.eval()

task = "pick up the black bowl between the plate and the ramekin and place it on the plate"
prompt = f"In: What action should the robot take to {task}?\nOut:"

# 取第一帧
img = Image.fromarray(images[0][::-1])
inputs = processor(prompt, img).to("cuda:0", dtype=torch.bfloat16)

with torch.no_grad():
    generated = lora_model.generate(
        input_ids=inputs['input_ids'],
        pixel_values=inputs['pixel_values'],
        attention_mask=inputs['attention_mask'],
        max_new_tokens=10,
        do_sample=False
    )

# 看原始输出
input_len = inputs['input_ids'].shape[1]
new_token_ids = generated[0, input_len:]
all_token_ids = generated[0]

print("输入 token 数量:", input_len)
print("生成的 token 数量:", len(new_token_ids))
print("\n生成的 token IDs:", new_token_ids.tolist())
print("\n解码后的文本:")
for i, tid in enumerate(new_token_ids):
    text = processor.tokenizer.decode(tid)
    print(f"  token {i}: ID={tid.item()}, 文本='{text}'")

# 同时看看原始模型（不加 LoRA）的输出
print("\n\n--- 原始模型的输出 ---")
with torch.no_grad():
    generated_base = base_model.generate(
        input_ids=inputs['input_ids'],
        pixel_values=inputs['pixel_values'],
        attention_mask=inputs['attention_mask'],
        max_new_tokens=10,
        do_sample=False
    )

new_base_ids = generated_base[0, input_len:]
print("生成的 token IDs:", new_base_ids.tolist())
print("\n解码后的文本:")
for i, tid in enumerate(new_base_ids):
    text = processor.tokenizer.decode(tid)
    print(f"  token {i}: ID={tid.item()}, 文本='{text}'")
