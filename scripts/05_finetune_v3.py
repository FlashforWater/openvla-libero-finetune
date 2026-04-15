"""
OpenVLA LoRA 微调 v3 - 使用 ActionTokenizer
核心改进：只在动作 token 上计算损失
"""

import os
import torch
import numpy as np
import h5py
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import LoraConfig, get_peft_model

from action_tokenizer import ActionTokenizer

# 路径配置（可通过环境变量覆盖）
DEFAULT_HDF5 = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--yifengzhu-hf--LIBERO-datasets/snapshots/"
    "f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial/"
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)
HDF5_PATH = os.environ.get("LIBERO_HDF5", DEFAULT_HDF5)
SAVE_PATH = os.environ.get("OPENVLA_LORA_V3", os.path.expanduser("~/openvla-lora-libero-v3"))

# ========== 第一步：数据集（带 ActionTokenizer）==========
class LiberoDatasetV3(Dataset):
    def __init__(self, hdf5_path, processor, action_tokenizer, task_description, max_demos=50):
        self.processor = processor
        self.action_tokenizer = action_tokenizer
        self.prompt = f"In: What action should the robot take to {task_description}?\nOut:"
        self.images = []
        self.actions = []
        
        with h5py.File(hdf5_path, 'r') as f:
            demo_keys = [k for k in f['data'].keys() if k.startswith('demo_')]
            demo_keys = sorted(demo_keys, key=lambda x: int(x.split('_')[1]))[:max_demos]
            
            for key in demo_keys:
                imgs = f[f'data/{key}/obs/agentview_rgb'][:]
                acts = f[f'data/{key}/actions'][:]
                for i in range(len(imgs)):
                    self.images.append(imgs[i][::-1].copy())
                    self.actions.append(acts[i].astype(np.float32))
        
        print(f"数据集: {len(self.images)} 样本, {len(demo_keys)} 个演示")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx])
        action = self.actions[idx]
        
        # 用 processor 处理图像和文本
        inputs = self.processor(self.prompt, image)
        input_ids = inputs['input_ids'].squeeze(0)
        
        # ===== 关键改进：用 ActionTokenizer 编码动作 =====
        # 把连续动作值转为 token ID
        action_clipped = np.clip(action, -1, 1)
        discretized = np.digitize(action_clipped, self.action_tokenizer.bins)
        action_token_ids = self.action_tokenizer.tokenizer.vocab_size - discretized
        
        # 构建 labels：prompt 部分设为 -100（忽略），动作部分设为正确的 token ID
        labels = torch.full_like(input_ids, -100)  # 全部初始化为 -100
        # 把动作 token ID 追加到 input_ids 末尾，同时在 labels 对应位置放正确的 ID
        action_tokens = torch.tensor(action_token_ids, dtype=input_ids.dtype)
        
        # 拼接：input_ids + action_tokens
        full_input_ids = torch.cat([input_ids, action_tokens])
        # labels：prompt 部分 -100，动作部分是正确的 token ID
        full_labels = torch.cat([labels, action_tokens.clone()])
        # attention_mask 也要扩展
        attention_mask = inputs['attention_mask'].squeeze(0)
        full_attention_mask = torch.cat([attention_mask, torch.ones(7, dtype=attention_mask.dtype)])
        
        return {
            'input_ids': full_input_ids,
            'pixel_values': inputs['pixel_values'].squeeze(0),
            'attention_mask': full_attention_mask,
            'labels': full_labels,
        }

# ========== 第二步：加载模型 ==========
print("加载模型...")
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")

# 创建 ActionTokenizer
action_tokenizer = ActionTokenizer(processor.tokenizer, bins=256, min_action=-1, max_action=1)
print(f"ActionTokenizer: {action_tokenizer.n_bins} bins, 范围 [{action_tokenizer.min_action}, {action_tokenizer.max_action}]")
print(f"动作 token 起始 ID: {action_tokenizer.action_token_begin_idx}")

# LoRA 配置
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
)
model = get_peft_model(model, lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"可训练参数: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

# ========== 第三步：准备数据 ==========
print("\n准备数据...")
task = "pick up the black bowl between the plate and the ramekin and place it on the plate"

dataset = LiberoDatasetV3(HDF5_PATH, processor, action_tokenizer, task, max_demos=50)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

# 验证一个样本
sample = dataset[0]
print(f"\n验证样本:")
print(f"  input_ids 长度: {sample['input_ids'].shape}")
print(f"  labels 中非 -100 的数量: {(sample['labels'] != -100).sum().item()} (应该是 7)")
print(f"  labels 中的动作 token: {sample['labels'][sample['labels'] != -100].tolist()}")

# ========== 第四步：训练 ==========
print("\n开始训练...")
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=2e-5,
    weight_decay=0.01
)

num_epochs = 5
total_steps = num_epochs * len(dataloader)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

model.train()

for epoch in range(num_epochs):
    total_loss = 0
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to("cuda:0")
        pixel_values = batch['pixel_values'].to("cuda:0", dtype=torch.bfloat16)
        attention_mask = batch['attention_mask'].to("cuda:0")
        labels = batch['labels'].to("cuda:0")  # 使用正确的 labels！
        
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            labels=labels,  # 只在动作 token 上计算损失
        )
        
        loss = outputs.loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if (batch_idx + 1) % 200 == 0:
            avg = total_loss / num_batches
            lr = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch+1}/{num_epochs}, Batch {batch_idx+1}/{len(dataloader)}, Loss: {avg:.4f}, LR: {lr:.2e}")
    
    avg = total_loss / num_batches
    print(f"Epoch {epoch+1}/{num_epochs} 完成, 平均 Loss: {avg:.4f}")

# ========== 第五步：保存 ==========
model.save_pretrained(SAVE_PATH)
print(f"\n保存到: {SAVE_PATH}")
print("微调 v3 完成！")
