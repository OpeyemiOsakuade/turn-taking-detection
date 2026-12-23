from pathlib import Path
import torch
from transformers import AutoFeatureExtractor, HubertModel
import numpy as np
from .data import read_manifest, read_audio, write_manifest
import librosa


MODEL_NAME="facebook/hubert-base-ls960"
SR=16000
# Frozen HuBERT extraction and aligned explicit prosody.
def extract_prosody(audio,num_frames):
    f0, voiced, _=librosa.pyin(audio,sr=SR,fmin=60,fmax=500,frame_length=1024,hop_length=320,center=True)
    rms=librosa.feature.rms(y=audio,frame_length=1024,hop_length=320,center=True)[0]
    voiced=voiced & np.isfinite(f0)
    log_f0=np.zeros(len(f0),dtype=np.float32)
    log_f0[voiced]=np.log2(f0[voiced]/150.)
    times=(np.arange(num_frames)*320+199.5)/SR
    idx=np.clip(np.rint(times*SR/320).astype(int),0,len(f0)-1)
    f,v=log_f0[idx],voiced[idx]
    energy=np.interp(times,np.arange(len(rms))*320/SR,np.log(np.maximum(rms,1e-8)))
    delta=np.zeros(num_frames,dtype=np.float32)
    delta[1:]=np.where(v[1:] & v[:-1],np.diff(f),0.)
    return np.column_stack([f,v,energy,delta]).astype(np.float32)

def extract(root,out,splits,device="cpu",layer=9,context=4,prosody=False):
    if not 1<=layer<=12 or context<=0: raise ValueError("Invalid layer or context")
    processor=AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model=HubertModel.from_pretrained(MODEL_NAME).to(device).eval()
    model.requires_grad_(False)
    out=Path(out)
    for split in splits:
        records=[]
        for row in read_manifest(Path(root)/f"{split}.jsonl"):
            audio=read_audio(row,context)
            inputs=processor(audio,sampling_rate=SR,return_tensors="pt")
            with torch.inference_mode():
                features=model(inputs.input_values.to(device),output_hidden_states=True).hidden_states[layer][0].cpu().float().numpy()
            path=out/split/f"{row['utterance_id']}.npy"
            path.parent.mkdir(parents=True,exist_ok=True)
            np.save(path,features)
            updated={**row,"feature_path":str(path),"num_frames":len(features)}
            if prosody:
                p=path.with_suffix(".prosody.npy")
                np.save(p,extract_prosody(audio,len(features)))
                updated["prosody_path"]=str(p)
            records.append(updated)
        write_manifest(out/f"{split}.jsonl",records)
