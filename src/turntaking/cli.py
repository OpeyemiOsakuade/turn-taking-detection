import argparse
import json
from pathlib import Path
from .inference import EndpointPredictor,evaluate_audio,stream,benchmark
from .data import read_audio
from .policy import TurnPolicy
import pandas as pd

def main():
    parser=argparse.ArgumentParser(prog="turntaking")
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare"); p.add_argument("--data",default="data"); p.add_argument("--train-per-class",type=int,default=800); p.add_argument("--dev-per-class",type=int,default=200); p.add_argument("--test-per-class",type=int,default=200)
    p=sub.add_parser("audit"); p.add_argument("--data",default="data")
    p=sub.add_parser("extract"); p.add_argument("--data",default="data"); p.add_argument("--out",default="features/layer9"); p.add_argument("--device",default="cpu"); p.add_argument("--layer",type=int,default=9); p.add_argument("--context",type=float,default=4); p.add_argument("--prosody",action="store_true"); p.add_argument("--splits",nargs="+",choices=["train","dev","test"],default=["train","dev","test"])
    p=sub.add_parser("train"); p.add_argument("--features",default="features/layer9"); p.add_argument("--out",required=True); p.add_argument("--mode",choices=["linear","hubert","prosody","combined","finetune"],default="hubert"); p.add_argument("--device",default="cpu"); p.add_argument("--epochs",type=int); p.add_argument("--checkpoint")
    p=sub.add_parser("baseline"); p.add_argument("--data",default="data"); p.add_argument("--mode",choices=["rms","silero","smart4","smart8"],required=True)
    for cmd in ("stream","evaluate","benchmark"):
        p=sub.add_parser(cmd); p.add_argument("--checkpoint",required=True); p.add_argument("--context",type=float,default=4); p.add_argument("--device",default="cpu"); p.add_argument("--int8",action="store_true"); p.add_argument("--layer",type=int,choices=[9,12],default=9)
        if cmd=="evaluate": p.add_argument("--data",default="data"); p.add_argument("--out",required=True)
        else:
            p.add_argument("--audio",required=True)
            if cmd=="stream":
                p.add_argument("--threshold",type=float,required=True); p.add_argument("--consecutive",type=int,default=1); p.add_argument("--min-context",type=float,default=1); p.add_argument("--min-pause",type=float,default=0); p.add_argument("--vad",action="store_true"); p.add_argument("--chunk",type=float,default=.2); p.add_argument("--out",required=True)
    a=parser.parse_args()
    if a.command=="prepare":
        from .data import prepare
        prepare(a.data,a.train_per_class,a.dev_per_class,a.test_per_class); return
    if a.command=="audit":
        from .data import audit
        report=audit(a.data)
        print(json.dumps(report,indent=2))
        if any(report["id_overlap"].values()) or any(r["missing_audio"] for r in report["splits"].values()): raise SystemExit(1)
        return
    if a.command=="extract":
        from .features import extract
        extract(a.data,a.out,a.splits,a.device,a.layer,a.context,a.prosody); return
    if a.command=="train":
        from .train import train_gru,linear
        report=linear(a.features,a.out) if a.mode=="linear" else train_gru(a.features,a.out,a.mode,a.device,a.epochs or (10 if a.mode=="finetune" else 30),checkpoint=a.checkpoint)
    elif a.command=="baseline":
        from .baselines import run_baseline
        report=run_baseline(a.data,a.mode)
    else:
        predictor=EndpointPredictor(a.checkpoint,a.context,a.device,a.int8,a.layer)
        if a.command=="evaluate": report=evaluate_audio(a.data,a.out,predictor)
        elif a.command=="benchmark": report=benchmark(read_audio({"audio_path":a.audio,"utterance_id":a.audio}),predictor)
        else:
            audio=read_audio({"audio_path":a.audio,"utterance_id":a.audio})
            trace=pd.DataFrame(stream(audio,predictor,TurnPolicy(a.threshold,a.consecutive,a.min_context,a.min_pause),a.chunk,a.context,a.vad))
            Path(a.out).parent.mkdir(parents=True,exist_ok=True); trace.to_csv(a.out,index=False); report={"trace":a.out,"decisions":trace.decision.value_counts().to_dict()}
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
