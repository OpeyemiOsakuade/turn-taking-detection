"""RMS silence, Silero VAD and published Smart Turn comparison."""
from pathlib import Path
import numpy as np
from .data import read_manifest,read_audio
from .metrics import evaluate
import librosa
import torch
from silero_vad import load_silero_vad,get_speech_timestamps
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import WhisperFeatureExtractor
from sklearn.metrics import f1_score,roc_auc_score,accuracy_score

def low_energy(audio):
    rms=librosa.feature.rms(y=audio[-64000:],frame_length=1024,hop_length=320)[0]
    active=np.flatnonzero(rms>.1*rms.max())
    duration=min(len(audio),64000)/16000
    return max(0.,duration-active[-1]*320/16000) if len(active) else duration

def make_silero():
    model=load_silero_vad()
    def score(audio):
        audio=audio[-64000:]
        stamps=get_speech_timestamps(torch.from_numpy(audio).float(),model,sampling_rate=16000,threshold=.5,
          min_speech_duration_ms=100,min_silence_duration_ms=100,speech_pad_ms=0,return_seconds=False)
        return max(0.,(len(audio)-stamps[-1]["end"])/16000) if stamps else -1.
    return score

def make_smart_turn(context=8):
    path=hf_hub_download("pipecat-ai/smart-turn-v3",filename="smart-turn-v3.2-cpu.onnx",revision="f766f81")
    processor=WhisperFeatureExtractor(chunk_length=8)
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    session=ort.InferenceSession(path,sess_options=options,providers=["CPUExecutionProvider"])
    def score(audio):
        audio=audio[-int(context*16000):]
        audio=np.pad(audio,(128000-len(audio),0))
        inputs=processor(audio,sampling_rate=16000,return_tensors="np",padding="max_length",max_length=128000,truncation=True,do_normalize=True)
        return float(np.asarray(session.run(None,{session.get_inputs()[0].name:inputs.input_features.astype(np.float32)})[0]).reshape(-1)[0])
    return score

def run_baseline(root,mode):
    score=(low_energy if mode=="rms" else make_silero() if mode=="silero" else make_smart_turn(4 if mode=="smart4" else 8))
    def load(split):
        rows=read_manifest(Path(root)/f"{split}.jsonl")
        return np.array([r["label"] for r in rows]),np.array([score(read_audio(r)) for r in rows])
    if mode.startswith("smart"):
        return {s:evaluate(*load(s)) for s in ("dev","test")}
    y,p=load("train")
    candidates=np.arange(0,4.01,.02)
    threshold=float(max(candidates,key=lambda t:f1_score(y,p>=t,average="macro")))
    results={"train_selected_threshold":threshold}
    for s in ("dev","test"):
        y,p=load(s); pred=p>=threshold
        results[s]={"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro")),"auroc":float(roc_auc_score(y,p))}
    return results
