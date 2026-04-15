from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch

# 1. 加载模型和处理器
print("正在加载模型...")
processor = AutoProcessor.from_pretrained(
    "openvla/openvla-7b",
    trust_remote_code=True
)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")
print("模型加载完成！")

# 2. 创建测试图片（纯色图，仅验证流程）
image = Image.new("RGB", (224, 224), color=(128, 100, 80))
instruction = "pick up the red cup"

# 3. 处理输入
prompt = f"In: What action should the robot take to {instruction}?\nOut:"
inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)

# 4. 生成动作
print(f"指令: {instruction}")
print("正在生成动作...")
action = model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)

# 5. 查看结果
print(f"\n生成的动作 (7维):")
print(f"  x (左右):     {action[0]:.4f}")
print(f"  y (前后):     {action[1]:.4f}")
print(f"  z (上下):     {action[2]:.4f}")
print(f"  roll (翻转):  {action[3]:.4f}")
print(f"  pitch (俯仰): {action[4]:.4f}")
print(f"  yaw (偏航):   {action[5]:.4f}")
print(f"  gripper (夹爪): {action[6]:.4f}")
