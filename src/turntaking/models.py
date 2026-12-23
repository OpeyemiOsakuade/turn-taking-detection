import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import HubertModel

class TurnGRU(nn.Module):
    def __init__(self,input_dim=768,hidden_dim=128):
        super().__init__()
        self.gru=nn.GRU(input_dim,hidden_dim,batch_first=True)
        self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(hidden_dim,2))
    def forward(self,x,lengths):
        packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.gru(packed)
        return self.classifier(hidden[-1])

class FineTunedTurnModel(nn.Module):
    """Sequence classification and optional supervised HuBERT adaptation."""
    def __init__(self,checkpoint,unfreeze_from=7):
        super().__init__()
        from .features import MODEL_NAME
        self.hubert=HubertModel.from_pretrained(MODEL_NAME)
        self.hubert.encoder.layers=nn.ModuleList(self.hubert.encoder.layers[:9])
        self.hubert.config.num_hidden_layers=9
        self.hubert.requires_grad_(False)
        for layer in self.hubert.encoder.layers[unfreeze_from-1:]:
            layer.requires_grad_(True)
        self.turn_head=TurnGRU()
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.turn_head.load_state_dict(state)
    def forward(self,audio,attention_mask):
        features=self.hubert(audio,attention_mask=attention_mask).last_hidden_state
        lengths=attention_mask.sum(1)
        for kernel,stride in zip(self.hubert.config.conv_kernel,self.hubert.config.conv_stride):
            lengths=(lengths-kernel)//stride+1
        return self.turn_head(features,lengths.clamp(1,features.shape[1]))
