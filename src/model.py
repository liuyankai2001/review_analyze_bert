from torch import nn
import config
from transformers import AutoModel

class ReviewAnalyzeModel(nn.Module):

    def __init__(self,freeze_bert=True):
        super().__init__()

        self.bert = AutoModel.from_pretrained(str(config.PRETRAINED_MODELS_DIR / 'bert-base-chinese'))

        self.linear = nn.Linear(in_features=self.bert.config.hidden_size,out_features=1)
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad=False

    def forward(self,input_ids,attention_mask):
        # input_ids.shape [batch_size, seq_len]
        # attention_mask.shape [batch_size, seq_len]
        outputs = self.bert(input_ids=input_ids,attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:,0,:] # [batch_size, hidden_size]
        output = self.linear(cls_output).squeeze(dim=1) # [batch_size]
        return output # [batch_size]






        # # x.shape [batch_size, seq_len]
        # embed = self.embedding(x) # [batch_size, seq_len, embedding_dim]
        # output,_ = self.gru(embed) # [batch_size, seq_len, hidden_size]
        # last_hidden = output[:,-1,:]
        # res = self.linear(last_hidden).squeeze(dim=1)
        # return res #[batch_size, 1]