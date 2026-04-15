import os
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import numpy as np
import torch
import h5py

# ========== 1. 数据路径（可通过 LIBERO_HDF5 环境变量覆盖）==========
DEFAULT_HDF5 = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--yifengzhu-hf--LIBERO-datasets/snapshots/"
    "f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial/"
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)
filepath = os.environ.get("LIBERO_HDF5", DEFAULT_HDF5)

# ========== 2. 读取数据 ==========
print("正在读取演示数据...")
with h5py.File(filepath, 'r') as f:
    demo = f['data/demo_0']
    images = demo['obs/agentview_rgb'][:]
    actions = demo['actions'][:]
print(f"总帧数: {len(images)}, 图像尺寸: {images[0].shape}")

# ========== 3. 加载 OpenVLA ==========
print("\n正在加载 OpenVLA...")
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")
print("模型加载完成！")

# ========== 4. 测试 5 个时间步 ==========
task = "pick up the black bowl between the plate and the ramekin and place it on the plate"
prompt = f"In: What action should the robot take to {task}?\nOut:"

total = len(images)
test_frames = [0, total//4, total//2, 3*total//4, total-1]

print(f"\n任务: {task}")
print("=" * 70)

labels = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']

for frame_idx in test_frames:
    img_array = images[frame_idx][::-1]  # 翻转
    image = Image.fromarray(img_array.astype(np.uint8))

    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    pred = model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
    real = actions[frame_idx]

    print(f"\n帧 {frame_idx}/{total}:")
    print(f"  {'维度':<10} {'预测':>10} {'真实':>10} {'差距':>10}")
    print(f"  {'-'*40}")
    for j, label in enumerate(labels):
        print(f"  {label:<10} {pred[j]:>10.4f} {real[j]:>10.4f} {abs(pred[j]-real[j]):>10.4f}")

print("\n" + "=" * 70)
print("注意：预测和真实动作差距大是正常的！")
print("原因：OpenVLA 预训练在 BridgeV2 (WidowX) 上，")
print("      而 LIBERO 用的是 Franka Panda，动作空间不同。")
print("      这正是为什么需要 LoRA 微调来适应新机器人。")
