import os, json, time, traceback
from pathlib import Path
from typing import Any, Dict
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from huggingface_hub import hf_hub_download

import core

APP_DIR=Path(__file__).resolve().parent
MODEL_DIR=Path(os.getenv("EXAMYAR_MODEL_DIR",str(APP_DIR/"models")))
HF_REPO_ID=os.getenv("EXAMYAR_HF_REPO_ID","NextAITeam/GNN")
HF_TOKEN=os.getenv("HF_TOKEN") or None
PROCESS_THRESHOLD=float(os.getenv("EXAMYAR_PROCESS_THRESHOLD","0.90"))
GOAL_THRESHOLD=float(os.getenv("EXAMYAR_GOAL_THRESHOLD","0.90"))
N_ENSEMBLE=int(os.getenv("EXAMYAR_ENSEMBLE_SIZE","3"))

app=FastAPI(title="ExamYar Two-Gate Inference",version="1.0.0")
runtimes=[]
selected_device="CPU"
startup_seconds=0.0
load_errors=[]

class AnalyzeRequest(BaseModel):
    question: Dict[str,Any]
    proof_dag: Dict[str,Any]

def fetch_artifact(name, required=True):
    local=MODEL_DIR/name
    if local.exists() and local.stat().st_size>0: return local
    try:
        MODEL_DIR.mkdir(parents=True,exist_ok=True)
        p=hf_hub_download(repo_id=HF_REPO_ID,filename=name,repo_type="model",
                          token=HF_TOKEN,local_dir=str(MODEL_DIR))
        return Path(p)
    except Exception as e:
        if required: raise
        return None

class TorchRuntime:
    def __init__(self,path):
        self.model=core.ExamYarTwoGate().cpu()
        state=torch.load(path,map_location="cpu",weights_only=True)
        self.model.load_state_dict(state,strict=True)
        self.model.eval()
    def run(self,b):
        with torch.inference_mode():
            o=self.model({k:torch.from_numpy(v).float() for k,v in b.items()})
            return float(torch.sigmoid(o["process"]).item()),float(torch.sigmoid(o["goal"]).item())

class OpenVINORuntime:
    def __init__(self,path):
        import openvino as ov
        self.core=ov.Core()
        self.compiled=self.core.compile_model(str(path),"GPU")
        self.inputs={p.get_any_name():p for p in self.compiled.inputs}
        self.outputs=list(self.compiled.outputs)
    def run(self,b):
        inp={name:np.asarray(b[name],dtype=np.float32) for name in self.inputs}
        out=self.compiled(inp)
        p=float(1/(1+np.exp(-float(np.asarray(out[self.outputs[0]]).reshape(-1)[0]))))
        g=float(1/(1+np.exp(-float(np.asarray(out[self.outputs[1]]).reshape(-1)[0]))))
        return p,g

def load_all():
    global runtimes, selected_device, startup_seconds, PROCESS_THRESHOLD, GOAL_THRESHOLD
    t0=time.perf_counter()
    # Optional thresholds/config are fetched but never inferred from checkpoint weights.
    try:
        cfgp=fetch_artifact("thresholds.json",required=False)
        if cfgp:
            cfg=json.loads(cfgp.read_text(encoding="utf-8"))
            PROCESS_THRESHOLD=float(cfg.get("process_threshold",PROCESS_THRESHOLD))
            GOAL_THRESHOLD=float(cfg.get("goal_threshold",GOAL_THRESHOLD))
    except Exception as e: load_errors.append("thresholds: "+str(e))
    ov_core=None
    try:
        import openvino as ov
        ov_core=ov.Core()
    except Exception as e:
        load_errors.append("OpenVINO unavailable: "+str(e))
    runtimes=[]; onnx_paths=[]; pt_paths=[]
    for i in range(1,N_ENSEMBLE+1):
        op=fetch_artifact(f"examyar_two_gate_member_{i}.onnx",required=False)
        pp=fetch_artifact(f"examyar_two_gate_member_{i}.pt",required=True)
        onnx_paths.append(op); pt_paths.append(pp)
    if ov_core is not None and "GPU" in ov_core.available_devices and all(onnx_paths):
        try:
            runtimes=[OpenVINORuntime(p) for p in onnx_paths]
            selected_device="GPU"
        except Exception as e:
            load_errors.append("OpenVINO GPU compile failed; CPU fallback: "+repr(e))
            runtimes=[TorchRuntime(p) for p in pt_paths]; selected_device="CPU"
    else:
        runtimes=[TorchRuntime(p) for p in pt_paths]; selected_device="CPU"
    startup_seconds=time.perf_counter()-t0

@app.on_event("startup")
def startup():
    load_all()

@app.get("/")
def root():
    return {"ok":True,"service":"ExamYar two-gate proof verification","health":"/health","analyze":"/v1/analyze"}

@app.get("/health")
def health():
    return {"ok":True,"service":"ExamYar Two-Gate Inference",
            "inference_ready":len(runtimes)==N_ENSEMBLE,
            "ensemble_size":len(runtimes),"selected_device":selected_device,
            "openvino_available_devices":(getattr(getattr(runtimes[0],"core",None),"available_devices",[]) if runtimes and selected_device=="GPU" else []),
            "process_threshold":PROCESS_THRESHOLD,"goal_threshold":GOAL_THRESHOLD,
            "model_startup_seconds":round(startup_seconds,3),"load_errors":load_errors}

@app.post("/v1/analyze")
def analyze(req:AnalyzeRequest):
    if len(runtimes)!=N_ENSEMBLE:
        raise HTTPException(503,"Model ensemble is not ready; inspect /health.")
    t0=time.perf_counter()
    question=req.question
    dag=req.proof_dag
    sample={"sample_id":"site_request","question_id":str(question.get("question_id","site")),
            "family_group":"live","question":question,"proof_dag":dag,
            "process_label":0,"goal_label":0,"goal_mask":True,"weight":1.0}
    try:
        encoded=core.encode_record(sample)
        b=core.collate([encoded])
        # Fixed shape NumPy inputs in the exact training-time order.
        model_inputs={k:b[k].numpy().astype(np.float32) for k in ("gx","ga","gm","px","pa","pm","global")}
        ps=[]; gs=[]
        for rt in runtimes:
            p,g=rt.run(model_inputs); ps.append(p); gs.append(g)
        p=float(np.mean(ps)); g=float(np.mean(gs))
        audit=core.full_audit(question,dag)
        certified = bool(audit["process_certified"] and not audit["acceptance_blocked"])
        p_pass=(certified or (p>=PROCESS_THRESHOLD and audit["process_certified"] and not audit["process_hard_fail"]))
        g_pass=((audit["goal_match"]==1) or (g>=GOAL_THRESHOLD and audit["goal_match"]==1))
        accepted=bool(p_pass and g_pass and not audit["acceptance_blocked"])
        # Fail closed: non-accepted proofs are not displayed as valid.
        prediction="correct" if accepted else "wrong"
        if audit["process_hard_fail"]: error_type="invalid_reasoning"
        elif audit["goal_match"]==0: error_type="goal_mismatch"
        elif audit["rules"].get("unknown_rules"): error_type="unsupported"
        else: error_type="needs_review"
        elapsed=(time.perf_counter()-t0)*1000.0
        result={"status":"ok","prediction":prediction,"accepted":accepted,
                "confidence_percent":round(min(p,g)*100,2),
                "process_probability":round(p,6),"goal_probability":round(g,6),
                "process_threshold":PROCESS_THRESHOLD,"goal_threshold":GOAL_THRESHOLD,
                "process_gate_pass":p_pass,"goal_gate_pass":g_pass,
                "error_type":error_type,"review_required":not accepted,
                "decision_reason":"both gates and symbolic audit required",
                "symbolic_audit":audit,"first_invalid_step":(audit.get("topology",{}).get("first_invalid_step") or audit.get("rules",{}).get("first_invalid_step") or audit.get("rules",{}).get("first_unknown_step")),
                "member_probabilities":[{"process":round(x,6),"goal":round(y,6)} for x,y in zip(ps,gs)],
                "timing":{"total_inference_ms":round(elapsed,2),"preprocessing_included":True,
                          "model_load_excluded":True,"openvino_compile_excluded":True}}
        return {"ok":True,"result":result}
    except Exception as e:
        raise HTTPException(500,f"Inference error: {type(e).__name__}: {e}")
