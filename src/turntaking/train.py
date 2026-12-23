import json
import random
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch import nn
from .models import TurnGRU,FineTunedTurnModel
import numpy as np
from .data import read_manifest,read_audio
from .metrics import evaluate,select_threshold
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib
from transformers import AutoFeatureExtractor

# Training, best-dev checkpointing and fixed-threshold held-out evaluation
def save_evaluation(out,dev_y,dev_p,test_y=None,test_p=None,ids=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    policy=select_threshold(dev_y,dev_p)
    report={"development":evaluate(dev_y,dev_p),"policy":policy}
    np.savez(out/"dev_predictions.npz",labels=dev_y,probabilities=dev_p)
    if test_y is not None:
        report["test_default"]=evaluate(test_y,test_p)
        report["test_dev_selected"]=evaluate(test_y,test_p,policy["threshold"])
        np.savez(out/"test_predictions.npz",labels=test_y,probabilities=test_p)
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

def linear(root,out):
    def load(s):
        rows=read_manifest(Path(root)/f"{s}.jsonl")
        return np.stack([np.load(r["feature_path"]).mean(0) for r in rows]),np.array([r["label"] for r in rows])
    x,y=load("train")
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=42)).fit(x,y)
    d,dy=load("dev"); t,ty=load("test")
    Path(out).mkdir(parents=True,exist_ok=True)
    joblib.dump(model,Path(out)/"linear.joblib")
    return save_evaluation(out,dy,model.predict_proba(d)[:,1],ty,model.predict_proba(t)[:,1])

def train_gru(root,out,mode="hubert",device="cpu",epochs=30,seed=42,checkpoint=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    root,out=Path(root),Path(out); out.mkdir(parents=True,exist_ok=True)
    rows={s:read_manifest(root/f"{s}.jsonl") for s in ("train","dev","test")}
    fine=mode=="finetune"
    if mode in ("prosody","combined"):
        p=np.concatenate([np.load(r["prosody_path"]) for r in rows["train"]])
        mean,std=p.mean(0),np.maximum(p.std(0),1e-6)
        np.savez(out/"normalisation.npz",mean=mean,std=std)
    if fine:
        if checkpoint is None: raise ValueError("Fine-tuning requires a frozen GRU checkpoint")
        from .features import MODEL_NAME
        processor=AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    class Clips(Dataset):
        def __init__(self,s): self.rows=rows[s]
        def __len__(self): return len(self.rows)
        def __getitem__(self,i):
            r=self.rows[i]
            if fine: return read_audio(r,4),r["label"]
            if mode=="hubert": x=np.load(r["feature_path"])
            else:
                x=(np.load(r["prosody_path"])-mean)/std
                if mode=="combined": x=np.concatenate([np.load(r["feature_path"]),x],axis=1)
            return torch.from_numpy(x).float(),r["label"]
    def collate(batch):
        x,y=zip(*batch)
        if fine:
            inputs=processor(list(x),sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors="pt")
            return inputs.input_values,inputs.attention_mask,torch.tensor(y)
        return pad_sequence(x,batch_first=True),torch.tensor([len(v) for v in x]),torch.tensor(y)
    loaders={s:DataLoader(Clips(s),batch_size=4 if fine else 32,shuffle=s=="train",collate_fn=collate) for s in rows}
    model=(FineTunedTurnModel(checkpoint) if fine else TurnGRU({"hubert":768,"prosody":4,"combined":772}[mode])).to(device)
    opt=(torch.optim.AdamW([{"params":[p for p in model.hubert.parameters() if p.requires_grad],"lr":1e-5},{"params":model.turn_head.parameters(),"lr":1e-4}],weight_decay=1e-4)
         if fine else torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4))
    def forward(x,m): return model(x.to(device),m.to(device) if fine else m)
    def predict(s):
        model.eval(); y=[]; p=[]
        with torch.inference_mode():
            for x,m,labels in loaders[s]:
                p.extend(forward(x,m).softmax(1)[:,1].cpu().tolist()); y.extend(labels.tolist())
        return np.array(y),np.array(p)
    best=-1; stale=0; history=[]
    if fine:
        best=evaluate(*predict("dev"))["macro_f1"]
        torch.save(model.state_dict(),out/"best.pt")
    for epoch in range(epochs):
        model.train()
        if fine: model.hubert.eval()
        total=0.; opt.zero_grad()
        acc_steps=4 if fine else 1
        n_batches=len(loaders["train"])
        for i,(x,m,y) in enumerate(loaders["train"]):
            logits=forward(x,m); loss=nn.functional.cross_entropy(logits,y.to(device))
            group_size=min(acc_steps,n_batches-(i//acc_steps)*acc_steps)
            (loss/group_size).backward()
            if (i+1)%acc_steps==0 or i+1==n_batches:
                if fine: torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step(); opt.zero_grad()
            total+=loss.item()*len(y)
        metrics=evaluate(*predict("dev"))
        row={"epoch":epoch+1,"loss":total/len(rows["train"]),**metrics}
        history.append(row); print(json.dumps(row),flush=True)
        if metrics["macro_f1"]>best:
            best=metrics["macro_f1"]; stale=0; torch.save(model.state_dict(),out/"best.pt")
        else:
            stale+=1
            if stale >= (3 if fine else 5): break
    (out/"history.json").write_text(json.dumps(history,indent=2))
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True))
    dy,dp=predict("dev"); ty,tp=predict("test")
    return save_evaluation(out,dy,dp,ty,tp)
