"""
OpenVLA LoRA 微调脚本
在 LIBERO-Spatial 数据上微调 OpenVLA 以适应 Franka Panda 机器人
"""

import os
import torch
import numpy as np
import h5py
import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import LoraConfig, get_peft_model

# 路径配置（可通过环境变量覆盖）
DEFAULT_HDF5 = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--yifengzhu-hf--LIBERO-datasets/snapshots/"
    "f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial/"
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)
HDF5_PATH = os.environ.get("LIBERO_HDF5", DEFAULT_HDF5)
SAVE_PATH = os.environ.get("OPENVLA_LORA_V1", os.path.expanduser("~/openvla-lora-libero"))

# ========================================
# 第一步：定义数据集
# ========================================
class LiberoDataset(Dataset):
    """
    把 LIBERO 的 HDF5 数据变成 PyTorch Dataset
    每个样本 = (图像, 语言指令, 真实动作)
    """
    def __init__(self, hdf5_path, processor, task_description):
        self.processor = processor
        self.task_description = task_description
        self.prompt = f"In: What action should the robot take to {task_description}?\nOut:"
        
        # 读取所有演示的图像和动作
        self.images = []
        self.actions = []
        
        with h5py.File(hdf5_path, 'r') as f:
            # 遍历所有 demo
            demo_keys = [k for k in f['data'].keys() if k.startswith('demo_')]
            # 只用前 10 个 demo（节省时间和显存）
            demo_keys = sorted(demo_keys, key=lambda x: int(x.split('_')[1]))[:10]
            
            for key in demo_keys:
                imgs = f[f'data/{key}/obs/agentview_rgb'][:]
                acts = f[f'data/{key}/actions'][:]
                
                for i in range(len(imgs)):
                    self.images.append(imgs[i][::-1].copy())  # 翻转
                    self.actions.append(acts[i].astype(np.float32))
        
        print(f"数据集加载完成: {len(self.images)} 个样本, 来自 {len(demo_keys)} 个演示")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx])
        action = torch.tensor(self.actions[idx])
        
        # 用 processor 处理图像和文本
        inputs = self.processor(self.prompt, image)
        
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'pixel_values': inputs['pixel_values'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'actions': action
        }

# ========================================
# 第二步：加载模型并添加 LoRA
# ========================================
print("正在加载模型...")
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")

# 配置 LoRA
lora_config = LoraConfig(
    r=16,                       # rank：低秩矩阵的维度
    lora_alpha=32,              # 缩放系数
    lora_dropout=0.05,          # dropout 防止过拟合
    target_modules=[            # 对哪些层加 LoRA
        "q_proj", "v_proj",     # attention 的 query 和 value
    ],
    bias="none",
)

# 添加 LoRA adapter
model = get_peft_model(model, lora_config)

# 查看可训练参数量
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"可训练参数: {trainable_params:,} / 总参数: {total_params:,}")
print(f"可训练比例: {100 * trainable_params / total_params:.2f}%")

# ========================================
# 第三步：准备数据
# ========================================
print("\n正在准备数据集...")
task = "pick up the black bowl between the plate and the ramekin and place it on the plate"
dataset = LiberoDataset(HDF5_PATH, processor, task)

# 简单的 dataloader（batch_size=1 以节省显存）
dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

# ========================================
# 第四步：训练
# ========================================
print("\n开始训练...")
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=2e-5,
    weight_decay=0.01
)

num_epochs = 3
model.train()

for epoch in range(num_epochs):
    total_loss = 0
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        # 把数据送到 GPU
        input_ids = batch['input_ids'].to("cuda:0")
        pixel_values = batch['pixel_values'].to("cuda:0", dtype=torch.bfloat16)
        attention_mask = batch['attention_mask'].to("cuda:0")
        actions = batch['actions'].to("cuda:0", dtype=torch.bfloat16)
        
        # 前向传播：让模型生成动作 token
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            labels=input_ids,  # 自回归损失
        )
        
        loss = outputs.loss
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if (batch_idx + 1) % 50 == 0:
            avg_loss = total_loss / num_batches
            print(f"  Epoch {epoch+1}/{num_epochs}, Batch {batch_idx+1}/{len(dataloader)}, Loss: {avg_loss:.4f}")
    
    avg_loss = total_loss / num_batches
    print(f"Epoch {epoch+1}/{num_epochs} 完成, 平均 Loss: {avg_loss:.4f}")

# ========================================
# 第五步：保存 LoRA adapter
# ========================================
model.save_pretrained(SAVE_PATH)
print(f"\nLoRA adapter 已保存到: {SAVE_PATH}")
print("微调完成！")
