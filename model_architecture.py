# Exact model/encoder implementation copied from the training notebook.
import hashlib, re, math, xml.etree.ElementTree as ET
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN_DIM=96
GNN_LAYERS=3
MAX_GEOM_NODES=96
MAX_PROOF_NODES=64
HASH_DIM=48
GLOBAL_DIM=96
NUM_ERROR_CLASSES=11

# Convert geometry graphs and proof DAGs to model inputs. Crucial leakage controls:
# - Never encode answer labels, answer slot, variant kind, source verification, error_analysis,
#   proof validation status, group validation status, or reference-proof validation fields.
# - `error_type` is an auxiliary TARGET only; it is never included in node features.
# - `visual_only` geometry relations are represented with explicit low-confidence provenance.
# - SVG path geometry is used only when normalized or explicitly eligible; goal-leaking raw SVG is skipped.
GEOM_NODE_TYPES={"point":0,"segment":1,"triangle":2,"angle":3,"circle":4,"relation":5,"svg_path":6,"other":7}
PROOF_NODE_TYPES={"group":0,"inference":1,"context":2,"other":3}
GEOM_EDGE_TYPES=4
PROOF_EDGE_TYPES=6
ERROR_NAMES=["none","invalid_congruence","unsupported","circular","visual_only","false_generalization","correspondence","missing_premise","midpoint_or_perpendicular","other","conditional_or_unknown"]

def _hash_vector(text, dim=HASH_DIM):
    vec=np.zeros(dim,dtype=np.float32)
    toks=re.findall(r"[\w]+|[=≅⊥∠∥°′′-]",str(text).lower(),flags=re.UNICODE)
    for tok in toks:
        dig=hashlib.blake2b(tok.encode("utf-8"),digest_size=8).digest()
        idx=int.from_bytes(dig[:4],"little")%dim
        sign=1.0 if dig[4]&1 else -1.0
        vec[idx]+=sign
    norm=float(np.linalg.norm(vec))
    if norm>0: vec/=norm
    return vec


def _error_id(error_type, conditional=False):
    if conditional: return ERROR_NAMES.index("conditional_or_unknown")
    s=str(error_type or "").lower()
    if any(x in s for x in ["congruence_criterion","invalid_congruence","aaa","ssa","right_angle_only"]): key="invalid_congruence"
    elif "unsupported" in s: key="unsupported"
    elif "circular" in s: key="circular"
    elif "visual" in s: key="visual_only"
    elif "generalization" in s: key="false_generalization"
    elif "correspond" in s: key="correspondence"
    elif any(x in s for x in ["missing_premise","perpendicular_only","only_implies"]): key="missing_premise"
    elif any(x in s for x in ["midpoint","perpendicular"]): key="midpoint_or_perpendicular"
    elif s in ("none","", "other"): key="other"
    else: key="other"
    return ERROR_NAMES.index(key)


def _origin_code(origin):
    return {"explicit_given":1.0,"definition":0.75,"figure_mark":0.5,"svg_endpoint_mapping":0.35,"visual_only":-1.0,"synthetic_affine_layout":0.25}.get(str(origin),0.0)


def _segment_key(a,b):
    return "".join([str(a),str(b)])


def encode_geometry(question):
    qf=question.get("question_features",{}) or {}; entities=qf.get("entities",{}) or {}
    diagram=question.get("diagram",{}) or {}; gg=diagram.get("geometry_graph",{}) or {}
    ex=qf.get("extracted_features",{}) or {}
    is_synthetic=str(question.get("question_id","")).startswith("SYN_")
    has_precise_path_map=bool(diagram.get("svg_path_segment_map"))
    normalized_safe=bool(ex.get("normalized_svg_available") is True and ex.get("normalized_svg_leaks_goal") is False and diagram.get("normalized_svg"))
    raw_leak=bool(ex.get("figure_leaks_goal") is True or ex.get("raw_source_figure_leaks_goal") is True)
    normalized_leak=bool(ex.get("normalized_svg_leaks_goal") is True)
    # A safe normalized SVG may be used even when the original raw SVG leaks the target.
    allow_svg=bool(is_synthetic or normalized_safe or ((not raw_leak and not normalized_leak) and (ex.get("raw_svg_input_eligible") is True or has_precise_path_map)))
    # Coordinates are trusted only for synthetic analytic layouts or source diagrams with explicit
    # endpoint-to-segment mappings. Text-label positions in generic SVGs are not geometric points.
    point_coord_origins=[str(n.get("coordinate_origin","")) for n in (diagram.get("geometry_graph",{}) or {}).get("nodes",[]) or [] if n.get("type")=="point" and n.get("x") is not None]
    coords_are_text_positions=bool(point_coord_origins) and all(x=="source_svg_text_position" for x in point_coord_origins)
    allow_coords=bool(is_synthetic or (has_precise_path_map and not raw_leak and not normalized_leak) or (allow_svg and not raw_leak and not coords_are_text_positions and bool(point_coord_origins)))
    raw_nodes=list(gg.get("nodes",[]) or [])
    points_raw=[n for n in raw_nodes if str(n.get("type","")).lower()=="point"]
    coord_vals=[(float(n.get("x",0)),float(n.get("y",0))) for n in points_raw if n.get("x") is not None and n.get("y") is not None]
    if coord_vals and allow_coords:
        xs=[v[0] for v in coord_vals]; ys=[v[1] for v in coord_vals]
        xmin,xmax=min(xs),max(xs); ymin,ymax=min(ys),max(ys)
    else: xmin=xmax=ymin=ymax=0.0
    nodes=[]; edges=[]; idmap={}; aliasmap={}
    def add_node(raw_id,typ,text,numeric=None,aliases=None):
        if raw_id in idmap: return idmap[raw_id]
        one=np.zeros(len(GEOM_NODE_TYPES),dtype=np.float32); one[GEOM_NODE_TYPES.get(typ,7)]=1
        nums=np.zeros(12,dtype=np.float32)
        if numeric is not None:
            n=np.asarray(numeric,dtype=np.float32).reshape(-1); nums[:min(12,len(n))]=n[:12]
        feat=np.concatenate([one,nums,_hash_vector(text)])
        idx=len(nodes); nodes.append(feat); idmap[raw_id]=idx
        if aliases:
            for al in aliases: aliasmap[str(al)]=idx
        aliasmap[str(raw_id)]=idx
        return idx
    def resolve_point(p):
        p=str(p)
        if p in aliasmap: return aliasmap[p]
        return add_node("pt:"+p,"point",p,[0,0,0,0,0,0,0,0,0,0,0,0],aliases=[p])
    def resolve_segment(a,b):
        a=str(a); b=str(b); key=_segment_key(a,b); rev=_segment_key(b,a)
        if key in aliasmap: return aliasmap[key]
        if rev in aliasmap: return aliasmap[rev]
        ia=resolve_point(a); ib=resolve_point(b)
        idx=add_node("seg:"+key,"segment",key,[0,0,0,0,0,0,2,0,0,0,0,0],aliases=[key,rev,"seg:"+key,"seg:"+rev])
        edges.extend([(ia,idx,1),(idx,ia,1),(ib,idx,1),(idx,ib,1)])
        return idx
    # Source geometry nodes (validation/extraction_coverage fields are deliberately ignored).
    for n in raw_nodes:
        typ=str(n.get("type","other")).lower()
        if typ=="svg_path" and not allow_svg: continue
        rid=str(n.get("id",f"node_{len(nodes)}"))
        x=n.get("x"); y=n.get("y"); hasxy=bool(allow_coords and x is not None and y is not None and typ=="point")
        xn=0.0; yn=0.0
        if hasxy:
            xn=2*(float(x)-xmin)/max(xmax-xmin,1e-6)-1
            yn=2*(float(y)-ymin)/max(ymax-ymin,1e-6)-1
        drawn=n.get("drawn",None)
        drawn_val=1.0 if drawn is True else (-1.0 if drawn is False else 0.0)
        endpoints=n.get("endpoints") or n.get("vertices") or []
        origin=n.get("origin") or n.get("drawn_origin") or n.get("coordinate_origin")
        cov=float(n.get("drawn_path_coverage",0) or 0)
        aliases=[rid]
        if typ=="point": aliases.append(rid)
        if typ=="segment":
            sid=rid.replace("seg:","")
            aliases.extend([sid,"seg:"+sid])
        if typ=="triangle":
            tid=rid.replace("tri:",""); aliases.extend([tid,"tri:"+tid])
        text=" ".join([rid,typ," ".join(map(str,endpoints))])
        numeric=[xn,yn,float(hasxy),drawn_val,float(drawn is not None),0.0,float(len(endpoints)),_origin_code(origin),float(hasxy),cov,float(origin=="visual_only"),float(typ=="svg_path")]
        add_node(rid,typ,text,numeric,aliases=aliases)
    # Complete semantic entities when a source graph omits a node.
    for p in entities.get("points",[]) or []: resolve_point(p)
    segment_specs=entities.get("segments",[]) or []
    endpoints_map=entities.get("segment_endpoints",{}) or {}
    for seg in segment_specs:
        if isinstance(seg,dict):
            sid=str(seg.get("id","")); ep=seg.get("endpoints") or endpoints_map.get(sid)
            if ep and len(ep)>=2:
                resolve_segment(ep[0],ep[1])
            elif sid:
                # Most source segment IDs are two point labels; graph nodes provide exact endpoints where needed.
                m=re.match(r"^(.)(.+)$",sid)
                if m: resolve_segment(m.group(1),m.group(2))
        elif isinstance(seg,str) and len(seg)>=2:
            resolve_segment(seg[0],seg[1:])
    for tri in entities.get("triangles",[]) or []:
        verts=entities.get("triangle_vertex_order",{}).get(tri) or list(str(tri))
        tid="tri:"+str(tri)
        idx=add_node(tid,"triangle",str(tri),[0,0,0,0,0,0,float(len(verts)),0,0,0,0,0],aliases=[str(tri),tid])
        for p in verts:
            ip=resolve_point(p); edges.extend([(ip,idx,1),(idx,ip,1)])
    # Incidence edges from all source segment/triangle nodes.
    for n in raw_nodes:
        typ=str(n.get("type","")).lower(); rid=str(n.get("id",""))
        if rid not in idmap: continue
        idx=idmap[rid]
        if typ=="segment":
            for p in n.get("endpoints",[]) or []:
                ip=resolve_point(p); edges.extend([(ip,idx,1),(idx,ip,1)])
        elif typ=="triangle":
            for p in n.get("vertices",[]) or []:
                ip=resolve_point(p); edges.extend([(ip,idx,1),(idx,ip,1)])
    relations=list(gg.get("relations",[]) or qf.get("geometric_relations",[]) or [])
    # Relation participants are connected to a dedicated relation node; origin is a feature, not a proof verdict.
    relation_type_names=[]
    for ri,r in enumerate(relations):
        rtype=str(r.get("type","unknown")); origin=str(r.get("origin","unknown")); relation_type_names.append(rtype)
        rid="rel:"+str(r.get("id",ri))+":"+rtype
        visual=float(origin=="visual_only")
        idx=add_node(rid,"relation",rtype+" "+origin,[0,0,0,0,0,0,0,_origin_code(origin),0,0,visual,0])
        participants=[]
        for p in r.get("points",[]) or []: participants.append(resolve_point(p))
        for segpair in r.get("segments",[]) or []:
            if isinstance(segpair,(list,tuple)) and len(segpair)>=2: participants.append(resolve_segment(segpair[0],segpair[1]))
        for linepair in r.get("lines",[]) or []:
            if isinstance(linepair,(list,tuple)) and len(linepair)>=2: participants.append(resolve_segment(linepair[0],linepair[1]))
        for key in ["vertex","center","point"]:
            if r.get(key) is not None: participants.append(resolve_point(r[key]))
        if r.get("ray"):
            ray=str(r["ray"])
            if len(ray)>=2: participants.append(resolve_segment(ray[0],ray[1:]))
        if r.get("triangle"):
            tri=str(r["triangle"]); participants.append(add_node("tri:"+tri,"triangle",tri))
        for pidx in set(participants): edges.extend([(idx,pidx,2),(pidx,idx,2)])
    # Explicit givens not already represented by a structured relation are retained as relation nodes.
    rel_props={str(r.get("prop","")) for r in qf.get("givens",[]) or []}
    existing_text=" ".join(relation_type_names)
    for gi,g in enumerate(qf.get("givens",[]) or []):
        prop=str(g.get("prop","")); origin=str(g.get("origin","explicit_given"))
        if not prop: continue
        idx=add_node(f"given:{gi}","relation",prop+" "+origin,[0,0,0,0,0,0,0,_origin_code(origin),0,0,float(origin=="visual_only"),0])
        # Link labels mentioned in the given to existing point/segment nodes without inventing a relation type.
        labels=re.findall(r"(?<![A-Za-z])([A-Z][A-Za-z′']?)(?![A-Za-z])",prop)
        for lab in labels:
            if lab in aliasmap:
                pidx=aliasmap[lab]; edges.extend([(idx,pidx,2),(pidx,idx,2)])
    # SVG path mapping only where the source explicitly records endpoint-to-segment alignment.
    path_maps=(diagram.get("svg_path_segment_map",[]) or []) if (allow_svg and not raw_leak) else []
    if allow_svg and not raw_leak:
        primitive_ids={str(p.get("id")) for p in (diagram.get("svg_primitive_graph",{}) or {}).get("primitives",[]) or [] if p.get("element_type")=="path"}
        seen_paths=set()
        for pm in path_maps:
            pid=str(pm.get("source_path_id","")); seg=str(pm.get("segment_key",""))
            if not pid or not seg or (primitive_ids and pid not in primitive_ids): continue
            if pm.get("mapping_status") not in ("labelled_points_on_same_straight_svg_path","synthetic_exact_endpoint_mapping"): continue
            if pid not in seen_paths:
                pidx=add_node("svgpath:"+pid,"svg_path","mapped_svg_path",[0,0,0,0,0,0,0,0,0,0,0,1])
                seen_paths.add(pid)
            else: pidx=aliasmap.get("svgpath:"+pid)
            sidx=aliasmap.get(seg) or aliasmap.get("seg:"+seg)
            if sidx is not None: edges.extend([(pidx,sidx,3),(sidx,pidx,3)])
    # Node degree is a structural feature; fill numeric slot 5.
    deg=Counter()
    for a,b,e in edges: deg[a]+=1; deg[b]+=1
    for idx in range(len(nodes)): nodes[idx][8+5]=min(deg[idx],20)/20.0
    if not nodes:
        nodes=[np.concatenate([np.eye(len(GEOM_NODE_TYPES),dtype=np.float32)[7],np.zeros(12,dtype=np.float32),np.zeros(HASH_DIM,dtype=np.float32)])]
    gx=np.stack(nodes).astype(np.float32)
    # Global features: 48-dim hash of question context + 48 structural numeric values.
    context=[]
    for g in qf.get("givens",[]) or []: context.append(str(g.get("prop","")))
    context.extend(map(str,qf.get("goal",[]) or []))
    context.append(str((qf.get("topic") or {}).get("normalized_label","")))
    pdag=None
    if question.get("proof_dag"): pdag=question.get("proof_dag")
    numeric=[]
    point_count=sum(1 for n in nodes if n[0:len(GEOM_NODE_TYPES)].argmax()==GEOM_NODE_TYPES["point"])
    type_counts=[sum(1 for n in nodes if int(np.argmax(n[:len(GEOM_NODE_TYPES)]))==i) for i in range(len(GEOM_NODE_TYPES))]
    if allow_svg:
        if normalized_safe:
            primitive_graph=diagram.get("normalized_svg_primitive_graph") or {}
        elif not raw_leak:
            primitive_graph=diagram.get("svg_primitive_graph",{}) or {}
        else:
            primitive_graph={}
    else:
        primitive_graph={}
    primitives=primitive_graph.get("primitives",[]) or []
    pcounts=Counter(p.get("element_type","other") for p in primitives)
    numeric.extend([len(entities.get("points",[]) or []),len(entities.get("segments",[]) or []),len(entities.get("triangles",[]) or []),len(qf.get("givens",[]) or []),len(qf.get("goal",[]) or []),len(qf.get("sub_goals",[]) or []),len(relations),len(nodes),len(edges),type_counts[0],type_counts[1],type_counts[2],type_counts[3],type_counts[4],type_counts[5],type_counts[6],sum(1 for r in relations if r.get("origin")=="explicit_given"),sum(1 for r in relations if r.get("origin")=="definition"),sum(1 for r in relations if r.get("origin")=="visual_only"),float(allow_coords),float(allow_svg),pcounts.get("path",0),pcounts.get("circle",0),pcounts.get("text",0),pcounts.get("line",0),pcounts.get("polygon",0)])
    difficulty=str(qf.get("difficulty","unknown")).lower(); numeric.extend([float(difficulty=="easy"),float(difficulty=="medium"),float(difficulty=="hard")])
    numeric.extend([float(ex.get("needs_construction",False)),float(ex.get("has_auxiliary_segment_not_drawn",False)),float(len(path_maps) if allow_svg and isinstance(path_maps,list) else 0),float(pcounts.get("path",0)>0),float(pcounts.get("text",0)>0),float(pcounts.get("circle",0)>0)])
    numeric=(numeric+[0.0]*48)[:48]
    global_x=np.concatenate([_hash_vector(" ".join(context)),np.asarray(numeric,dtype=np.float32)]).astype(np.float32)
    return gx,edges,global_x


def encode_proof(proof):
    groups=proof.get("groups",[]) or []; inferences=proof.get("inferences",[]) or []
    nodes=[]; edges=[]; group_idx={}; inf_idx={}
    def add(typ,text,numeric):
        one=np.zeros(len(PROOF_NODE_TYPES),dtype=np.float32); one[PROOF_NODE_TYPES.get(typ,3)]=1
        nums=np.zeros(10,dtype=np.float32); n=np.asarray(numeric,dtype=np.float32).reshape(-1); nums[:min(10,len(n))]=n[:10]
        idx=len(nodes); nodes.append(np.concatenate([one,nums,_hash_vector(text)])); return idx
    for g in groups:
        gid=str(g.get("id")); backing=g.get("backing") or {}; btype=str(backing.get("type","none"))
        props=g.get("propositions",[]) or []; text=" ".join(map(str,props))+" "+btype+" "+str(backing.get("value",""))
        bt={"none":0,"explicit_given":1,"definition":2,"star_reference":3,"visual_only":4}.get(btype,5)
        group_idx[gid]=add("group",text,[0,len(props),float(bool(backing)),bt,float(btype=="star_reference"),0,0,0,0,0])
    for inf in inferences:
        iid=str(inf.get("id")); rule=str(inf.get("rule","unknown")); corr=str(inf.get("vertex_correspondence") or "")
        premises=inf.get("premise_groups",[]) or []
        inf_idx[iid]=add("inference",rule+" "+corr,[1,len(premises),float(bool(corr)),0,0,0,0,0,0,0])
    for inf in inferences:
        ii=inf_idx[str(inf.get("id"))]
        for p in inf.get("premise_groups",[]) or []:
            if str(p) in group_idx:
                gi=group_idx[str(p)]; edges.extend([(gi,ii,1),(ii,gi,3)])
        c=str(inf.get("conclusion_group"))
        if c in group_idx:
            gi=group_idx[c]; edges.extend([(ii,gi,2),(gi,ii,4)])
    for g in groups:
        b=g.get("backing") or {}
        if b.get("type")=="star_reference":
            dst=group_idx.get(str(g.get("id")))
            targets=b.get("target_group_ids") or ([b.get("target_group_id")] if b.get("target_group_id") else [])
            for t in targets:
                src=group_idx.get(str(t))
                if src is not None and dst is not None: edges.extend([(src,dst,5),(dst,src,5)])
    if not nodes:
        one=np.zeros(len(PROOF_NODE_TYPES),dtype=np.float32); one[3]=1
        nodes=[np.concatenate([one,np.zeros(10,dtype=np.float32),np.zeros(HASH_DIM,dtype=np.float32)])]
    px=np.stack(nodes).astype(np.float32)
    return px,edges


def encode_sample(sample):
    q=sample["question"]
    # The question object is separate from proof_dag in real records; synthetic records use the same schema.
    geom_x,geom_edges,global_x=encode_geometry(q)
    proof_x,proof_edges=encode_proof(sample["proof_dag"])
    return {"geom_x":geom_x,"geom_edges":geom_edges,"proof_x":proof_x,"proof_edges":proof_edges,
            "global_x":global_x,"y":int(sample["label"]),"error":(0 if int(sample["label"])==1 else _error_id(sample.get("error_type"),sample.get("conditional",False))),
            "weight":float(sample.get("weight",1.0)),"domain":sample.get("domain","real"),"sample_id":sample.get("sample_id"),
            "question_uid":sample.get("question_uid"),"family_group":sample.get("family_group"),"conditional":bool(sample.get("conditional",False))}

class RelationalGraphEncoder(nn.Module):
    def __init__(self,in_dim,edge_types,hidden=HIDDEN_DIM,layers=GNN_LAYERS,dropout=0.15):
        super().__init__(); self.edge_types=edge_types; self.hidden=hidden
        self.input=nn.Sequential(nn.Linear(in_dim,hidden),nn.LayerNorm(hidden),nn.GELU())
        self.rel=nn.ModuleList([nn.ModuleList([nn.Linear(hidden,hidden,bias=False) for _ in range(edge_types)]) for _ in range(layers)])
        self.update=nn.ModuleList([nn.Sequential(nn.Linear(hidden*2,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,hidden)) for _ in range(layers)])
        self.norm=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout=nn.Dropout(dropout)
    def forward(self,x,adj,mask):
        h=self.input(x)*mask.unsqueeze(-1)
        for li in range(len(self.rel)):
            agg=torch.zeros_like(h)
            for ei in range(self.edge_types):
                a=adj[:,ei]
                deg=a.sum(dim=-1,keepdim=True).clamp_min(1.0)
                msg=torch.bmm(a,self.rel[li][ei](h))/deg
                agg=agg+msg
            delta=self.update[li](torch.cat([h,agg],dim=-1))
            h=self.norm[li](h+self.dropout(delta))*mask.unsqueeze(-1)
        denom=mask.sum(dim=1,keepdim=True).clamp_min(1.0)
        mean=(h*mask.unsqueeze(-1)).sum(dim=1)/denom
        maxv=h.masked_fill(mask.unsqueeze(-1)==0,-1e4).max(dim=1).values
        return torch.cat([mean,maxv],dim=-1)


class ExamYarMultiBranchGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry_encoder=RelationalGraphEncoder(len(GEOM_NODE_TYPES)+12+HASH_DIM,GEOM_EDGE_TYPES)
        self.proof_encoder=RelationalGraphEncoder(len(PROOF_NODE_TYPES)+10+HASH_DIM,PROOF_EDGE_TYPES)
        self.global_encoder=nn.Sequential(nn.Linear(GLOBAL_DIM,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(0.15))
        fusion_dim=HIDDEN_DIM*4+128
        self.fusion=nn.Sequential(nn.Linear(fusion_dim,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(0.2),nn.Linear(192,96),nn.GELU())
        self.valid_head=nn.Linear(96,1)
        self.error_head=nn.Linear(96,NUM_ERROR_CLASSES)
    def forward(self,batch):
        g=self.geometry_encoder(batch["geom_x"],batch["geom_adj"],batch["geom_mask"])
        p=self.proof_encoder(batch["proof_x"],batch["proof_adj"],batch["proof_mask"])
        z=self.fusion(torch.cat([g,p,self.global_encoder(batch["global_x"])],dim=-1))
        return {"valid":self.valid_head(z).squeeze(-1),"error":self.error_head(z)}



def collate_inference(item):
    def branch(xkey, ekey, edge_types, max_nodes):
        x=item[xkey]
        n=x.shape[0]
        if n>max_nodes:
            raise ValueError(f"{xkey} contains {n} nodes; training limit is {max_nodes}.")
        X=torch.zeros((1,max_nodes,x.shape[1]),dtype=torch.float32)
        A=torch.zeros((1,edge_types,max_nodes,max_nodes),dtype=torch.float32)
        M=torch.zeros((1,max_nodes),dtype=torch.float32)
        X[0,:n]=torch.from_numpy(x)
        M[0,:n]=1
        A[0,0,torch.arange(n),torch.arange(n)]=1.0
        for src,dst,et in item[ekey]:
            if 0<=src<n and 0<=dst<n and 0<=et<edge_types:
                A[0,et,dst,src]=1.0
        return X,A,M
    gx,ga,gm=branch("geom_x","geom_edges",GEOM_EDGE_TYPES,MAX_GEOM_NODES)
    px,pa,pm=branch("proof_x","proof_edges",PROOF_EDGE_TYPES,MAX_PROOF_NODES)
    return (gx,ga,gm,px,pa,pm,torch.from_numpy(item["global_x"]).float().unsqueeze(0))

class InferenceWrapper(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core=core
    def forward(self, geom_x, geom_adj, geom_mask, proof_x, proof_adj, proof_mask, global_x):
        out=self.core({"geom_x":geom_x,"geom_adj":geom_adj,"geom_mask":geom_mask,
                       "proof_x":proof_x,"proof_adj":proof_adj,"proof_mask":proof_mask,
                       "global_x":global_x})
        return out["valid"],out["error"]
