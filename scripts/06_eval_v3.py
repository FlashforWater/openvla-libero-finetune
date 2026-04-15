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
LORA_PATH = os.environ.get("OPENVLA_LORA_V3", os.path.expanduser("~/openvla-lora-libero-v3"))

with h5py.File(hdf5_path, 'r') as f:
    test_images = f['data/demo_15/obs/agentview_rgb'][:]
    test_actions = f['data/demo_15/actions'][:]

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
labels = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']

total = len(test_images)
test_frames = [0, total//4, total//2, 3*total//4, total-1]

print("=" * 70)
print(f"任务: {task}")
print(f"测试: demo_15 (模型没见过)")
print("=" * 70)

for frame_idx in test_frames:
    img = Image.fromarray(test_images[frame_idx][::-1])
    inputs = processor(prompt, img).to("cuda:0", dtype=torch.bfloat16)
    pred = lora_model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
    real = test_actions[frame_idx]

    print(f"\n帧 {frame_idx}/{total}:")
    print(f"  {'维度':<10} {'预测':>10} {'真实':>10} {'差距':>10}")
    print(f"  {'-'*40}")
    for j, label in enumerate(labels):
        print(f"  {label:<10} {pred[j]:>10.4f} {real[j]:>10.4f} {abs(pred[j]-real[j]):>10.4f}")

# 多样性检查
print("\n" + "=" * 70)
print("预测多样性检查:")
preds = []
for frame_idx in [0, 20, 40, 60, 80]:
    if frame_idx < len(test_images):
        img = Image.fromarray(test_images[frame_idx][::-1])
        inputs = processor(prompt, img).to("cuda:0", dtype=torch.bfloat16)
        pred = lora_model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
        preds.append(pred)
        print(f"  帧{frame_idx}: x={pred[0]:.4f}, y={pred[1]:.4f}, z={pred[2]:.4f}, gripper={pred[6]:.4f}")

preds = np.array(preds)
print(f"\n各维度标准差:")
for j, label in enumerate(labels):
    print(f"  {label}: {preds[:, j].std():.6f}")
