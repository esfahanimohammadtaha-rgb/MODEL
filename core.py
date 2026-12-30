# Auto-generated from ExamYar_TwoGate_Geometry_Training.ipynb
import re, json, hashlib, copy
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
SEED=20261123
HIDDEN=128
LAYERS=3
MAX_PROOF_NODES=128
MAX_GEOM_NODES=160
HASH_DIM=96
GLOBAL_DIM=192
NODE_DIM=32+HASH_DIM+32
DEVICE="cpu"
def getv(d,*keys,default=None):
    for k in keys:
        if isinstance(d,dict) and k in d and d[k] is not None: return d[k]
    return default
def prop_list(x):
    if x is None: return []
    if isinstance(x,str): return [x]
    if isinstance(x,list): return [str(v) for v in x if v is not None]
    if isinstance(x,dict):
        for k in ("prop","proposition","statement","goal","text","value"):
            if k in x: return prop_list(x[k])
    return [str(x)]

# 4) Canonical proposition utilities and conservative symbolic audit
def norm_text(s):
    s=str(s or "").strip().lower()
    s=s.replace("△","tri").replace("∠","ang").replace("≅","congruent").replace("≈","=").replace("＝","=")
    s=s.replace("′","'").replace("’","'").replace(" ","")
    s=s.replace("ي","ی").replace("ك","ک")
    return s

def prop_list(x):
    if x is None: return []
    if isinstance(x,str): return [x]
    if isinstance(x,list): return [str(v) for v in x if v is not None]
    if isinstance(x,dict):
        for k in ("prop","proposition","statement","goal","text","value"):
            if k in x: return prop_list(x[k])
    return [str(x)]

def canonical_prop(s):
    raw=str(s or "").strip()
    compact="".join(raw.lower().split())
    compact=compact.replace("△","tri").replace("triangle","tri").replace("≅","congruent")
    compact=compact.replace("iscongruentto","congruent").replace("همنهشت","congruent").replace("هم‌نهشتی","congruent")
    m=re.search(r"tri([A-Za-z]{3})congruenttri([A-Za-z]{3})",compact,re.I)
    if m: return "TRICONG:"+m.group(1).upper()+":"+m.group(2).upper()
    m=re.fullmatch(r"([A-Za-z]{2})=([A-Za-z]{2})",compact,re.I)
    if m:
        a="".join(sorted(m.group(1).upper())); b="".join(sorted(m.group(2).upper()))
        return "SEGEQ:"+":".join(sorted((a,b)))
    return norm_text(raw)

def collect_groups(dag):
    groups=getv(dag,"groups","nodes",default=[]) or []
    out={}
    for g in groups:
        if isinstance(g,dict):
            gid=str(getv(g,"id","group_id",default=f"G{len(out)+1}"))
            out[gid]=g
    return out

def parse_triangle_congruence(text):
    s=str(text or "").replace(" ","")
    m=re.search(r"(?:△|tri(?:angle)?)([A-Za-zΑ-Ωα-ω]{3}).{0,12}?(?:≅|congruent|~)(?:△|tri(?:angle)?)([A-Za-zΑ-Ωα-ω]{3})",s,re.I)
    if not m:
        m=re.search(r"triangle([A-Za-z]{3}).{0,16}?(?:congruent|≅)(?:triangle)([A-Za-z]{3})",s,re.I)
    return (m.group(1).upper(),m.group(2).upper()) if m else None

def parse_side_eq(text):
    s=str(text or "")
    for token in ("segment","Segment","SEGMENT","seg:","SEG:","seg","SEG","(",")",":"):
        s=s.replace(token,"")
    s="".join(s.split())
    m=re.fullmatch(r"([A-Za-z]{2})=([A-Za-z]{2})",s,re.I)
    if not m: return None
    a="".join(sorted(m.group(1).upper())); b="".join(sorted(m.group(2).upper()))
    return tuple(sorted((a,b)))

def side_pairs_from_triangles(t1,t2):
    pairs=set()
    for i in range(3):
        a="".join(sorted(t1[i]+t1[(i+1)%3]))
        b="".join(sorted(t2[i]+t2[(i+1)%3]))
        pairs.add(tuple(sorted((a,b))))
    return pairs

def parse_angle_eq(text):
    s=norm_text(text)
    m=re.search(r"ang([A-Za-z]{3})=ang([A-Za-z]{3})",s,re.I)
    return (m.group(1).upper(),m.group(2).upper()) if m else None

def angle_eq_corresponds(a1,a2,t1,t2):
    mapping={t1[i]:t2[i] for i in range(3)}
    if all(ch in mapping for ch in a1) and all(ch in t2 for ch in a2):
        expected="".join(mapping[ch] for ch in a1)
        return expected==a2 or expected[::-1]==a2
    reverse={v:k for k,v in mapping.items()}
    if all(ch in reverse for ch in a1) and all(ch in t1 for ch in a2):
        expected="".join(reverse[ch] for ch in a1)
        return expected==a2 or expected[::-1]==a2
    return False

def right_angle_vertices(text, triangle):
    s=norm_text(text); found=set()
    for v in triangle:
        if re.search(rf"(?:ang{v}=90|90=ang{v}|rightangleat{v}|{v}isright)",s):
            found.add(v)
    return found

def dag_topology_audit(dag):
    groups=collect_groups(dag); infs=getv(dag,"inferences","edges",default=[]) or []
    errors=[]; deps=defaultdict(set); derived=set(); first_invalid_step=None
    for inf in infs:
        if not isinstance(inf,dict):
            errors.append("malformed_inference"); continue
        before=len(errors); iid=str(getv(inf,"id",default="I?"))
        premises=[str(x) for x in (getv(inf,"premise_groups","premises",default=[]) or [])]
        concl=str(getv(inf,"conclusion_group","conclusion",default=""))
        istatus=str(getv(getv(inf,"validation",default={}),"status",default="")).lower()
        if istatus in {"invalid","wrong","false"}: errors.append(f"{iid}:inference_marked_invalid")
        if concl not in groups: errors.append(f"{iid}:missing_conclusion_group:{concl}")
        if not premises: errors.append(f"{iid}:no_premises")
        for p in premises:
            if p not in groups: errors.append(f"{iid}:missing_premise_group:{p}")
            if p==concl: errors.append(f"{iid}:self_cycle")
            deps[concl].add(p)
        if concl: derived.add(concl)
        if len(errors)>before and first_invalid_step is None: first_invalid_step=iid
    # Premises must be backed by a given/definition/figure fact or derived by an inference.
    for inf in infs:
        if not isinstance(inf,dict): continue
        iid=str(getv(inf,"id",default="I?"))
        for pid in (getv(inf,"premise_groups",default=[]) or []):
            pid=str(pid); g=groups.get(pid,{})
            backing=getv(g,"backing",default=None)
            if backing is None and pid not in derived:
                errors.append(f"{iid}:premise_has_no_given_or_derived_support:{pid}")
                if first_invalid_step is None: first_invalid_step=iid
            elif isinstance(backing,dict) and backing.get("type")=="star_reference":
                target=str(backing.get("target_group_id",""))
                if target not in derived:
                    errors.append(f"{iid}:star_reference_target_not_derived:{pid}")
                    if first_invalid_step is None: first_invalid_step=iid
    visiting=set(); visited=set()
    def dfs(node):
        if node in visiting: return False
        if node in visited: return True
        visiting.add(node)
        for p in deps.get(node,()):
            if p in deps and not dfs(p): return False
        visiting.remove(node); visited.add(node); return True
    acyclic=all(dfs(node) for node in list(deps))
    if not acyclic:
        errors.append("cyclic_dependency")
        if first_invalid_step is None: first_invalid_step="cycle"
    for gid,g in groups.items():
        status=str(getv(getv(g,"validation",default={}),"status",default="")).lower()
        if status in {"invalid","wrong","false"}: errors.append(f"group_marked_invalid:{gid}")
    return {"ok":not errors,"errors":errors,"first_invalid_step":first_invalid_step,
            "group_count":len(groups),"inference_count":len(infs),"acyclic":acyclic}

SUPPORTED_RULES={
 "SSS","SAS","ASA","AAS","RHS","RHA","CPCTC","REFLEXIVE_PROPERTY",
 "MIDPOINT_DEFINITION","ANGLE_BISECTOR_DEFINITION","PERPENDICULAR_BISECTOR_DEFINITION",
 "VERTICAL_ANGLES","SEGMENT_ADDITION","ANGLE_ADDITION","ALTITUDE_DEFINITION",
 "PARALLEL_ALTERNATE_INTERIOR","PARALLEL_CORRESPONDING","PERPENDICULAR_RIGHT_ANGLE",
 "ISOSCELES_BASE_ANGLES","EQUILATERAL_TRIANGLE","TRANSITIVE_PROPERTY","SYMMETRY"
}

def symbolic_rule_audit(dag):
    groups=collect_groups(dag); infs=getv(dag,"inferences",default=[]) or []
    errors=[]; unknown=[]; first_invalid_step=None; first_unknown_step=None
    for inf in infs:
        if not isinstance(inf,dict): continue
        before=len(errors); before_unknown=len(unknown)
        iid=str(getv(inf,"id",default="I?"))
        rule=str(getv(inf,"rule","rule_name",default="")).upper().replace(" ","_").replace("-","_")
        premises=[str(x) for x in (getv(inf,"premise_groups",default=[]) or [])]
        concl=str(getv(inf,"conclusion_group",default=""))
        ptxt=[]
        for pid in premises:
            if pid in groups: ptxt += prop_list(getv(groups[pid],"propositions","claims","text"))
        ctxt=prop_list(getv(groups.get(concl,{}),"propositions","claims","text"))
        pnorm=[norm_text(x) for x in ptxt]; cnorm=[norm_text(x) for x in ctxt]
        if rule in {"SSA","ASS","AAA","RADIUS_DEFINITION","RADIUS_PROPERTY"}:
            errors.append(f"invalid_or_irrelevant_rule:{rule}:{concl}")
            if first_invalid_step is None: first_invalid_step=iid
            continue
        if rule not in SUPPORTED_RULES:
            unknown.append(rule or "MISSING_RULE")
            if first_unknown_step is None: first_unknown_step=iid
            continue
        if rule in {"SSS","SAS","ASA","AAS","RHS","RHA"}:
            triangles=[parse_triangle_congruence(x) for x in ctxt]
            triangles=[x for x in triangles if x]
            if not triangles:
                errors.append(f"{rule}:conclusion_not_triangle_congruence:{concl}")
            else:
                t1,t2=triangles[0]
                side_eqs={parse_side_eq(x) for x in ptxt}; side_eqs.discard(None)
                corresponding=side_pairs_from_triangles(t1,t2)
                matched_sides={pair for pair in corresponding if pair in side_eqs or (pair[1],pair[0]) in side_eqs}
                angle_pairs=[parse_angle_eq(x) for x in ptxt]
                angle_pairs=[x for x in angle_pairs if x and angle_eq_corresponds(x[0],x[1],t1,t2)]
                if rule=="SSS" and len(matched_sides)<3:
                    errors.append(f"SSS:need_3_corresponding_equal_sides:{concl}")
                elif rule=="SAS":
                    included=False; pairs=list(matched_sides)
                    for i in range(len(pairs)):
                        for j in range(i+1,len(pairs)):
                            a=set(pairs[i][0]) & set(pairs[j][0])
                            b=set(pairs[i][1]) & set(pairs[j][1])
                            if len(a)==1 and len(b)==1:
                                v1=next(iter(a)); v2=next(iter(b))
                                if any(eq[0][1]==v1 and eq[1][1]==v2 for eq in angle_pairs): included=True
                    if len(matched_sides)<2 or not included:
                        errors.append(f"SAS:included_angle_or_two_corresponding_sides_missing:{concl}")
                elif rule in {"ASA","AAS"}:
                    centers={(eq[0][1],eq[1][1]) for eq in angle_pairs}
                    distinct=len({a for a,b in centers})>=2 and len({b for a,b in centers})>=2
                    if not distinct or len(matched_sides)<1:
                        errors.append(f"{rule}:need_two_corresponding_angles_and_corresponding_side:{concl}")
                elif rule in {"RHS","RHA"}:
                    r1=set().union(*(right_angle_vertices(x,t1) for x in ptxt))
                    r2=set().union(*(right_angle_vertices(x,t2) for x in ptxt))
                    if not r1 or not r2:
                        errors.append(f"{rule}:explicit_right_angle_evidence_missing:{concl}")
                    else:
                        h1="".join(sorted(ch for ch in t1 if ch not in r1))
                        h2="".join(sorted(ch for ch in t2 if ch not in r2))
                        hyp=tuple(sorted((h1,h2)))
                        if hyp not in side_eqs and (hyp[1],hyp[0]) not in side_eqs:
                            errors.append(f"{rule}:hypotenuse_equality_missing:{concl}")
                        elif rule=="RHS" and len(matched_sides)<2:
                            errors.append(f"RHS:leg_equality_missing:{concl}")
                        elif rule=="RHA" and not angle_pairs:
                            errors.append(f"RHA:acute_angle_correspondence_missing:{concl}")
        elif rule=="CPCTC":
            if not any(parse_triangle_congruence(x) for x in ptxt):
                errors.append(f"CPCTC:missing_prior_congruence:{concl}")
        elif rule=="REFLEXIVE_PROPERTY":
            if not any(norm_text(x) in cnorm for x in ptxt) and not any(re.search(r"([A-Za-z]{2})=\\1",x) for x in ctxt):
                errors.append(f"REFLEXIVE:identity_not_supported:{concl}")
        elif rule=="MIDPOINT_DEFINITION":
            if not any("midpoint" in norm_text(x) or "نقطه‌میانی" in norm_text(x) for x in ptxt):
                errors.append(f"MIDPOINT:missing_midpoint_premise:{concl}")
        elif rule=="ANGLE_BISECTOR_DEFINITION":
            if not any("bisect" in norm_text(x) or "نیمساز" in norm_text(x) for x in ptxt):
                errors.append(f"ANGLE_BISECTOR:missing_definition_premise:{concl}")
        elif rule=="PERPENDICULAR_BISECTOR_DEFINITION":
            if not any("perpendicularbisector" in norm_text(x) or "عمودمنصف" in norm_text(x) for x in ptxt):
                errors.append(f"PERP_BISECTOR:missing_definition_premise:{concl}")
        elif rule=="VERTICAL_ANGLES":
            if not any("intersect" in norm_text(x) or "تقاطع" in norm_text(x) for x in ptxt):
                errors.append(f"VERTICAL_ANGLES:intersection_not_established:{concl}")
        elif rule in {"PARALLEL_ALTERNATE_INTERIOR","PARALLEL_CORRESPONDING"}:
            if not any("parallel" in norm_text(x) or "موازی" in norm_text(x) for x in ptxt):
                errors.append(f"{rule}:parallel_premise_missing:{concl}")
        elif rule=="ALTITUDE_DEFINITION":
            if not any("altitude" in norm_text(x) or "ارتفاع" in norm_text(x) for x in ptxt):
                errors.append(f"ALTITUDE:definition_premise_missing:{concl}")
        elif rule=="PERPENDICULAR_RIGHT_ANGLE":
            if not any("perpendicular" in norm_text(x) or "عمود" in norm_text(x) for x in ptxt):
                errors.append(f"PERPENDICULAR:premise_missing:{concl}")
        elif rule in {"SEGMENT_ADDITION","ANGLE_ADDITION","ISOSCELES_BASE_ANGLES","EQUILATERAL_TRIANGLE","TRANSITIVE_PROPERTY","SYMMETRY"}:
            if not ptxt: errors.append(f"{rule}:premises_empty:{concl}")
        if len(errors)>before and first_invalid_step is None: first_invalid_step=iid
        if len(unknown)>before_unknown and first_unknown_step is None: first_unknown_step=iid
    return {"ok":not errors and not unknown,"errors":errors,"unknown_rules":sorted(set(unknown)),
            "first_invalid_step":first_invalid_step,"first_unknown_step":first_unknown_step}

def final_goal_match(question, dag):
    qf=getv(question,"question_features","features",default={}) or {}
    goals=prop_list(getv(qf,"goal","target","claim",default=getv(question,"goal","target",default=[])))
    if not goals: return None,"question_goal_missing"
    groups=collect_groups(dag); infs=getv(dag,"inferences",default=[]) or []
    used_as_premise={str(p) for inf in infs for p in (getv(inf,"premise_groups",default=[]) or [])}
    terminal=[]
    for gid,g in groups.items():
        if gid not in used_as_premise:
            terminal += prop_list(getv(g,"propositions","claims","text"))
    have={canonical_prop(x) for x in terminal}; want=[canonical_prop(x) for x in goals]
    matched=[g for g in want if g in have]
    if len(matched)==len(want): return 1,"all_goals_exactly_present_in_terminal_groups"
    return 0,"goal_not_exactly_reached"

def full_audit(question, dag):
    topo=dag_topology_audit(dag); rule=symbolic_rule_audit(dag)
    gm,gm_reason=final_goal_match(question,dag)
    hard_fail=not topo["ok"] or bool(rule["errors"])
    certified=topo["ok"] and rule["ok"]
    return {"topology":topo,"rules":rule,"goal_match":gm,"goal_reason":gm_reason,
            "process_hard_fail":hard_fail,"process_certified":certified,
            "acceptance_blocked":hard_fail or not certified or gm is not True}


# 6) Graph encoders: geometry graph + proof DAG + question features
# Deterministic hash features; permutation-invariant message passing; no answer-slot index leakage.
def hash_vec(text, dim=HASH_DIM):
    v=np.zeros(dim,dtype=np.float32)
    for tok in re.findall(r"[\w']+|[=≅∠△⊥∥]",str(text).lower(),flags=re.UNICODE):
        h=int(hashlib.blake2b(tok.encode("utf-8"),digest_size=8).hexdigest(),16)
        v[h%dim] += 1.0 if (h>>8)&1 else -1.0
    n=np.linalg.norm(v)
    if n>0: v/=n
    return v

def add_node(nodes, typ, text, extra=""):
    vec=np.concatenate([hash_vec(typ,32),hash_vec(text,HASH_DIM),hash_vec(extra,32)]).astype(np.float32)
    nodes.append(vec); return len(nodes)-1

NODE_DIM=32+HASH_DIM+32
def geometry_graph_arrays(question):
    qf=question.get("question_features",{}) or {}
    diagram=question.get("diagram",{}) or {}
    gg=getv(diagram,"geometry_graph",default=getv(qf,"geometry_graph",default={})) or {}
    nodes=[]; edges=[]
    for n in (gg.get("nodes",[]) or []):
        idx=add_node(nodes,getv(n,"type",default="geom_node"),json.dumps(n,ensure_ascii=False,sort_keys=True,default=str),
                     getv(n,"origin","source","drawn",default=""))
        edges.append((idx,idx))
    for r in (gg.get("relations",[]) or []):
        ridx=add_node(nodes,"geom_relation",json.dumps(r,ensure_ascii=False,sort_keys=True,default=str),getv(r,"origin",default=""))
        for key in ("segment_id","point_id","angle_id","entity_id"):
            val=r.get(key)
            if val:
                for j,n in enumerate(gg.get("nodes",[]) or []):
                    if str(n.get("id"))==str(val): edges.extend([(j,ridx),(ridx,j)])
    # preserve SVG-derived structural information without promoting drawing coordinates to axioms
    svg=str(getv(diagram,"svg","svg_source_exact",default="") or "")
    svg_stats=f"paths={svg.count('<path')} circles={svg.count('<circle')} lines={svg.count('<line')} texts={svg.count('<text')}"
    if not nodes: add_node(nodes,"geometry_missing",svg_stats,"no_structured_graph")
    return nodes,edges,svg_stats

def proof_graph_arrays(dag):
    groups=collect_groups(dag); infs=getv(dag,"inferences",default=[]) or []
    nodes=[]; edges=[]; id_to_idx={}
    for gid,g in groups.items():
        text=" | ".join(prop_list(getv(g,"propositions","claims","text")))
        back=getv(g,"backing",default={}) or {}
        idx=add_node(nodes,"proof_group",text,json.dumps(back,ensure_ascii=False,sort_keys=True,default=str))
        id_to_idx[gid]=idx
    for k,inf in enumerate(infs):
        rule=str(getv(inf,"rule",default="MISSING_RULE"))
        concl=str(getv(inf,"conclusion_group",default=""))
        idx=add_node(nodes,"inference",rule,json.dumps(inf.get("validation",{}),sort_keys=True))
        for p in getv(inf,"premise_groups",default=[]) or []:
            if str(p) in id_to_idx: edges.append((id_to_idx[str(p)],idx))
        if concl in id_to_idx: edges.append((idx,id_to_idx[concl]))
    if not nodes: add_node(nodes,"empty_proof","EMPTY","")
    return nodes,edges

def global_features(question, dag):
    qf=question.get("question_features",{}) or {}
    diagram=question.get("diagram",{}) or {}
    givens=getv(qf,"givens",default=question.get("givens",[])) or []
    goal=getv(qf,"goal",default=question.get("goal",[])) or []
    rels=getv(qf,"geometric_relations",default=[]) or []
    rules=getv(qf,"required_or_candidate_rules",default={}) or {}
    topic=getv(getv(qf,"topic",default={}),"normalized_label","db_text",default=question.get("topic",""))
    txt=json.dumps({"givens":givens,"goal":goal,"relations":rels,"rules":rules,"topic":topic,
                    "definitions":qf.get("definitions_and_aliases",[]),
                    "diagram_graph":diagram.get("geometry_graph",{})},ensure_ascii=False,sort_keys=True,default=str)
    # hashed textual global plus counts and presence flags
    v=hash_vec(txt,GLOBAL_DIM-24)
    gg=diagram.get("geometry_graph",{}) or {}
    svg=str(diagram.get("svg","") or "")
    counts=np.asarray([len(givens),len(goal) if isinstance(goal,list) else 1,len(rels),
                       len(gg.get("nodes",[]) or []),len(gg.get("relations",[]) or []),
                       len(collect_groups(dag)),len(getv(dag,"inferences",default=[]) or []),
                       len(rules.get("essential",[]) or []),len(rules.get("alternative_candidates",[]) or []),
                       svg.count("<path"),svg.count("<circle"),svg.count("<text"),
                       int(bool(gg)),int(bool(svg)),int(bool(givens)),int(bool(goal)),
                       0,0,0,0,0,0,0,0],dtype=np.float32)
    counts=np.log1p(counts)
    return np.concatenate([v,counts]).astype(np.float32)

def pack_graph(nodes, edges, max_nodes):
    n=min(len(nodes),max_nodes)
    x=np.zeros((max_nodes,NODE_DIM),np.float32); adj=np.zeros((max_nodes,max_nodes),np.float32); mask=np.zeros(max_nodes,np.float32)
    if n:
        x[:n]=np.asarray(nodes[:n],np.float32); mask[:n]=1
        for a,b in edges:
            if a<n and b<n: adj[a,b]=1; adj[b,a]=1
        # self-loops
        adj[np.arange(n),np.arange(n)]=1
    return x,adj,mask

def encode_record(r):
    gn,ge,svgstats=geometry_graph_arrays(r["question"])
    pn,pe=proof_graph_arrays(r["proof_dag"])
    gx,ga,gm=pack_graph(gn,ge,MAX_GEOM_NODES)
    px,pa,pm=pack_graph(pn,pe,MAX_PROOF_NODES)
    glob=global_features(r["question"],r["proof_dag"])
    return {"gx":gx,"ga":ga,"gm":gm,"px":px,"pa":pa,"pm":pm,"global":glob,
            "yp":float(r["process_label"]),"yg":float(r["goal_label"] or 0),
            "mg":float(r["goal_mask"]),"weight":float(r.get("weight",1.0)),
            "group":r["family_group"],"id":r["sample_id"],"synthetic":r.get("synthetic",False)}

class EncodedDataset(Dataset):
    def __init__(self, rows): self.rows=[encode_record(x) for x in rows]
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

def collate(batch):
    out={}
    for k in ("gx","ga","gm","px","pa","pm","global","yp","yg","mg","weight"):
        out[k]=torch.tensor(np.stack([b[k] for b in batch]),dtype=torch.float32)
    out["id"]=[b["id"] for b in batch]; out["group"]=[b["group"] for b in batch]
    return out


# 7) Two-head multi-branch graph network
class RelGraphBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.self_lin=nn.Linear(dim,dim)
        self.msg_lin=nn.Linear(dim,dim)
        self.norm=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,dim*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(dim*2,dim))
        self.drop=nn.Dropout(dropout)
    def forward(self,x,adj,mask):
        deg=adj.sum(-1,keepdim=True).clamp_min(1.0)
        msg=torch.bmm(adj,x)/deg
        h=self.self_lin(x)+self.msg_lin(msg)
        x=self.norm(x+self.drop(F.gelu(h)))
        x=self.norm(x+self.drop(self.ff(x)))
        return x*mask.unsqueeze(-1)

class GraphEncoder(nn.Module):
    def __init__(self, node_dim, hidden, layers):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(node_dim,hidden),nn.LayerNorm(hidden),nn.GELU())
        self.blocks=nn.ModuleList([RelGraphBlock(hidden) for _ in range(layers)])
    def forward(self,x,adj,mask):
        h=self.proj(x)
        for b in self.blocks: h=b(h,adj,mask)
        mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        mx=h.masked_fill(mask.unsqueeze(-1)==0,-1e4).max(1).values
        mx=torch.where(torch.isfinite(mx),mx,torch.zeros_like(mx))
        return torch.cat([mean,mx],dim=-1)

class ExamYarTwoGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.geom=GraphEncoder(NODE_DIM,HIDDEN,LAYERS)
        self.proof=GraphEncoder(NODE_DIM,HIDDEN,LAYERS)
        self.global_encoder=nn.Sequential(nn.Linear(GLOBAL_DIM,HIDDEN),nn.LayerNorm(HIDDEN),nn.GELU(),
                                           nn.Dropout(0.15),nn.Linear(HIDDEN,HIDDEN),nn.GELU())
        fusion_dim=HIDDEN*5
        self.fusion=nn.Sequential(nn.Linear(fusion_dim,HIDDEN*2),nn.LayerNorm(HIDDEN*2),nn.GELU(),
                                  nn.Dropout(0.20),nn.Linear(HIDDEN*2,HIDDEN),nn.GELU())
        self.process_head=nn.Linear(HIDDEN,1)
        self.goal_head=nn.Linear(HIDDEN,1)
        self.error_head=nn.Linear(HIDDEN,8)
    def forward(self,b):
        g=self.geom(b["gx"],b["ga"],b["gm"])
        p=self.proof(b["px"],b["pa"],b["pm"])
        q=self.global_encoder(b["global"])
        h=self.fusion(torch.cat([g,p,q],dim=-1))
        return {"process":self.process_head(h).squeeze(-1),
                "goal":self.goal_head(h).squeeze(-1),
                "error":self.error_head(h)}

def move_batch(b,device=DEVICE):
    return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in b.items()}

print("Model params:",sum(p.numel() for p in ExamYarTwoGate().parameters()))
