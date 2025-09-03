import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from model import ReviewAnalyzeModel
import config
from tokenizer import JiebaTokenizer
from dataset import get_dataloader
from predict import predict_batch

def evaluate(dataloader, model, device):
    total_count = 0
    correct_count = 0
    for batch in tqdm(dataloader,desc='评估中'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['label'].float().to(device)
        outputs = predict_batch(input_ids,attention_mask,model)
        for output,target in zip(outputs,targets):
            output = 1 if output>0.5 else 0
            total_count+=1
            if output==target:
                correct_count+=1
    return correct_count / total_count


def run_evaluate():
    # 加载资源
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODELS_DIR / 'bert-base-chinese')
    model = ReviewAnalyzeModel().to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))
    dataloader = get_dataloader(False)
    acc = evaluate(dataloader,model,device)
    print("======== 评估结果 ========")
    print(f"acc:{acc}")

if __name__ == '__main__':
    run_evaluate()