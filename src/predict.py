import torch
from transformers import AutoTokenizer

import config
from model import ReviewAnalyzeModel
from tokenizer import JiebaTokenizer

def predict_batch(input_ids,attention_mask,model):
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids,attention_mask)
        return torch.sigmoid(outputs).tolist()



def predict(user_input, model, tokenizer, device):
    tokenized = tokenizer([user_input],padding='max_length',max_length=config.SEQ_LEN,return_tensors='pt')
    input_ids = tokenized['input_ids'].to(device)
    attention_mask = tokenized['attention_mask'].to(device)
    batch_result = predict_batch(input_ids,attention_mask,model)
    return batch_result[0]



def run_predict():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODELS_DIR / 'bert-base-chinese')
    model = ReviewAnalyzeModel().to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))
    print("请输入评价：（q或者quit退出）")
    while True:
        user_input = input("> ")
        if user_input in ['q','quit']:
            print("程序已退出！")
            break
        if user_input.strip()=='':
            print('请输入评价')
            continue
        result = predict(user_input,model,tokenizer,device)
        if result>0.5:
            print(f"好评（置信度：{result}）")
        else:

            print(f'差评：（置信度：{1-result}）')

if __name__ == '__main__':
    run_predict()