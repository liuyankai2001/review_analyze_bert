import time

import torch
from torch import nn
from torch import optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer

import config
from dataset import get_dataloader
from model import ReviewAnalyzeModel


def train_one_epoch(model, dataloader, loss_function, optimizer, device):
    epoch_total_loss = 0
    model.train()
    for batch in tqdm(dataloader,desc="训练中"): # inputs.shape: [batch, seq_len] targets.shape: [batch]
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['label'].float().to(device)
        optimizer.zero_grad()
        output = model(input_ids,attention_mask) # [batch_size]
        loss = loss_function(output,targets)
        loss.backward()
        optimizer.step()
        epoch_total_loss+=loss
    return epoch_total_loss / len(dataloader)


def train():
    # 选择设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ReviewAnalyzeModel().to(device)
    dataloader = get_dataloader()
    # 损失函数
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(),lr=config.LEARNING_RATE)
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))
    best_loss = float('inf')
    for epoch in range(1,config.EPOCHS+1):
        print(f"========== Epoch: {epoch} ==========")
        avg_loss = train_one_epoch(model,dataloader,loss_function,optimizer,device)
        print(f"{avg_loss = }")
        writer.add_scalar("Loss",avg_loss,epoch)
        # 保存模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), config.MODELS_DIR / 'model.pt')
            print("保存模型成功")
        else:
            print("无需保存模型")

if __name__ == '__main__':
    train()