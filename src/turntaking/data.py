"""Manifest validation and optional balanced Smart Turn dataset preparation."""
import json
from pathlib import Path
from collections import Counter
import random
import numpy as np
from datasets import load_dataset, Audio
import soundfile as sf
import hashlib
import soundfile as sf

def read_manifest(path):
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows: raise ValueError(f"Empty manifest: {path}")
    ids = set()
    for row in rows:
        uid = row["utterance_id"]
        if not isinstance(uid,str) or not uid or uid in ids or Path(uid).name != uid or uid in {".",".."}:
            raise ValueError(f"Invalid or duplicate ID: {uid}")
        if row["label"] not in (0,1): raise ValueError("Expected binary label")
        ids.add(uid)
    return rows

def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")

def audit(root):
    splits={s: read_manifest(Path(root)/f"{s}.jsonl") for s in ("train","dev","test")}
    ids={s:{r["utterance_id"] for r in rows} for s,rows in splits.items()}
    overlaps={f"{a}/{b}":len(ids[a]&ids[b]) for a,b in (("train","dev"),("train","test"),("dev","test"))}
    report={s:{"samples":len(rows),"labels":dict(Counter(r["label"] for r in rows)),
                "sources":dict(Counter(r.get("source","unknown") for r in rows)),
                "missing_audio":sum(not Path(r["audio_path"]).is_file() for r in rows)}
            for s,rows in splits.items()}
    return {"splits":report,"id_overlap":overlaps}

def read_audio(row, context=None):
    audio,sr=sf.read(row["audio_path"],dtype="float32")
    if sr!=16000 or audio.ndim!=1 or len(audio)<400 or not np.isfinite(audio).all():
        raise ValueError(f"Expected finite mono 16 kHz audio (>=400 samples): {row['utterance_id']}")
    return audio if context is None else audio[-int(context*sr):]

def prepare(root, train_per_class=800, dev_per_class=200, test_per_class=200, seed=42):
    root=Path(root)
    rng=random.Random(seed)
    def collect(repo, quota):
        source=load_dataset(repo,split="train",streaming=True).cast_column("audio",Audio(sampling_rate=16000))
        buckets={0:[],1:[]}
        seen=set()
        for row in source:
            if row.get("language")!="eng" or row.get("endpoint_bool") not in (True,False): continue
            label=int(row["endpoint_bool"])
            if len(buckets[label])>=quota: continue
            uid=hashlib.sha256(str(row["id"]).encode()).hexdigest()[:32]
            if uid in seen: continue
            arr=np.asarray(row["audio"]["array"],dtype=np.float32)
            if arr.ndim!=1 or len(arr)<400 or not np.isfinite(arr).all(): continue
            seen.add(uid)
            buckets[label].append((uid,label,arr,str(row.get("dataset","unknown"))))
            if all(len(v)>=quota for v in buckets.values()): break
        if any(len(v)!=quota for v in buckets.values()): raise RuntimeError(f"Insufficient examples: {repo}")
        for v in buckets.values(): rng.shuffle(v)
        return buckets
    tr=collect("pipecat-ai/smart-turn-data-v3.2-train",train_per_class+dev_per_class)
    te=collect("pipecat-ai/smart-turn-data-v3.2-test",test_per_class)
    partitions={"train":sum([v[:train_per_class] for v in tr.values()],[]),
                "dev":sum([v[train_per_class:] for v in tr.values()],[]),
                "test":sum(te.values(),[])}
    seen=set()
    for split,items in partitions.items():
        rng.shuffle(items)
        rows=[]
        for uid,label,arr,source in items:
            if uid in seen: raise RuntimeError("ID overlaps across upstream partitions")
            seen.add(uid)
            path=root/"audio"/split/f"{uid}.wav"
            path.parent.mkdir(parents=True,exist_ok=True)
            sf.write(path,arr,16000,subtype="FLOAT")
            rows.append(dict(utterance_id=uid,label=label,audio_path=str(path),source=source,duration=len(arr)/16000))
        write_manifest(root/f"{split}.jsonl",rows)
