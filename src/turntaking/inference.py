import time
from pathlib import Path
import numpy as np
from .data import read_manifest, read_audio
from .metrics import evaluate, select_threshold
from .train import save_evaluation
from .policy import TurnPolicy
import torch
from torch import nn
from transformers import AutoFeatureExtractor, HubertModel
from .features import MODEL_NAME
from .models import TurnGRU
import torch
from silero_vad import load_silero_vad

class EndpointPredictor:
    """Rolling-window inference, optional INT8 compression and VAD gating."""
    def __init__(self,checkpoint,context=4,device="cpu",int8=False,layer=9):
        if int8 and device!="cpu": raise ValueError("Dynamic INT8 requires CPU")
        if layer not in (9,12) or context<=0: raise ValueError("Use 9 or 12 layers and positive context")
        self.torch=torch; self.device=device; self.context=context; self.layer=layer
        self.processor=AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        self.encoder=HubertModel.from_pretrained(MODEL_NAME).to(device).eval()
        if layer==9:
            self.encoder.encoder.layers=nn.ModuleList(self.encoder.encoder.layers[:9])
            self.encoder.config.num_hidden_layers=9
        self.head=TurnGRU().to(device).eval()
        self.head.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
        if int8:
            from torch.ao.quantization import quantize_dynamic
            self.encoder=quantize_dynamic(self.encoder,{nn.Linear},dtype=torch.qint8)
            self.head=quantize_dynamic(self.head,{nn.Linear,nn.GRU},dtype=torch.qint8)
    def __call__(self,audio):
        torch=self.torch
        audio=np.asarray(audio[-int(self.context*16000):],dtype=np.float32)
        if len(audio)<400: raise ValueError("Audio window too short")
        with torch.inference_mode():
            inp=self.processor(audio,sampling_rate=16000,return_tensors="pt").input_values.to(self.device)
            features=self.encoder(inp,output_hidden_states=self.layer==12)
            x=features.hidden_states[9] if self.layer==12 else features.last_hidden_state
            return self.head(x,torch.tensor([x.shape[1]])).softmax(1)[0,1].item()
    def sync(self):
        if self.device.startswith("cuda"): self.torch.cuda.synchronize()

def evaluate_audio(root,out,predict):
    values=[]
    for split in ("dev","test"):
        rows=read_manifest(Path(root)/f"{split}.jsonl")
        values.extend((np.array([r["label"] for r in rows]),np.array([predict(read_audio(r)) for r in rows])))
    return save_evaluation(out,*values)

def stream(audio,predict,policy,chunk_seconds=.2,context=4,vad=False):
    """Offline replay with causal audio windows, optional actual inference gating."""
    if not 0 < chunk_seconds <= context or policy.min_context>context:
        raise ValueError("Require 0 < chunk <= context and minimum context <= context")
    if policy.min_pause>0 and not vad: raise ValueError("Positive pause requires VAD")
    step=int(chunk_seconds*16000); window=int(context*16000)
    if step<1: raise ValueError("Chunk too short")
    speech_seen=False; speech_active=False; silence=0.; vad_pos=0
    policy.reset()
    if vad:
        vad_model=load_silero_vad(); vad_model.eval(); vad_model.reset_states()
    for end in range(step,len(audio)+step,step):
        end=min(end,len(audio))
        if vad:
            while vad_pos+512<=end:
                with torch.inference_mode():
                    speech_active=vad_model(torch.from_numpy(audio[vad_pos:vad_pos+512]).float(),16000).item()>=.5
                vad_pos+=512
                speech_seen |= speech_active
                silence=0. if speech_active else silence+512/16000
        elapsed=end/16000; prob=None; latency=None
        eligible=policy.eligible(elapsed,speech_seen,speech_active,silence)
        if eligible and not policy.ended and end>=400:
            predict.sync(); start=time.perf_counter()
            prob=predict(audio[max(0,end-window):end]); predict.sync()
            latency=(time.perf_counter()-start)*1000
        decision=policy.update(prob,elapsed,speech_seen,speech_active,silence) if end>=400 else "HOLD"
        yield dict(time=elapsed,probability=prob,decision=decision,latency_ms=latency,
                   speech_seen=speech_seen,speech_active=speech_active,silence_duration=silence)
        if end==len(audio): break

def benchmark(audio,predict,repeats=20):
    for _ in range(3): predict(audio)
    times=[]
    for _ in range(repeats):
        predict.sync(); start=time.perf_counter(); predict(audio); predict.sync()
        times.append((time.perf_counter()-start)*1000)
    return {"mean_ms":float(np.mean(times)),"median_ms":float(np.median(times)),
            "p95_ms":float(np.percentile(times,95)),"within_200ms_pct":float(100*np.mean(np.array(times)<=200))}
