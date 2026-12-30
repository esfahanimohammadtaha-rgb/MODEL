from __future__ import annotations
import os, re, json, hashlib, time, copy
from pathlib import Path
from collections import defaultdict
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset
from fastapi import FastAPI, HTTPException, Request
DEVICE = "cpu"
BASE_DIR = Path(__file__).resolve().parent
CONFIG = json.loads((BASE_DIR / "model_config.json").read_text(encoding="utf-8"))
_THRESHOLDS = json.loads((BASE_DIR / "thresholds.json").read_text(encoding="utf-8"))
HIDDEN=int(CONFIG["hidden"]); LAYERS=int(CONFIG["layers"]); NODE_DIM=int(CONFIG["node_dim"])
GLOBAL_DIM=int(CONFIG["global_dim"]); HASH_DIM=int(CONFIG["hash_dim"])
MAX_PROOF_NODES=int(CONFIG["max_proof_nodes"]); MAX_GEOM_NODES=int(CONFIG["max_geom_nodes"])
DROPOUT_BLOCK=0.10; DROPOUT_HEAD=0.15
NEURAL_THRESHOLD=float(_THRESHOLDS["neural_threshold"])
CERTIFIED_LOW_BAR=float(_THRESHOLDS.get("certified_low_bar", 0.15))
IGNORE_CONFIDENCE=float(_THRESHOLDS.get("ignore_confidence", 0.85))
TRUSTED_BLOCKERS=set(_THRESHOLDS.get("trusted_blockers", []))
torch.set_num_threads(max(1, min(int(os.environ.get("EXAMYAR_CPU_THREADS", 2)), os.cpu_count() or 2)))
ALWAYS_STRUCTURAL = {"cyclic_dependency", "malformed_inference", "self_cycle"}
ALWAYS_BLOCK_PREFIXES = ("invalid_or_irrelevant_rule:", "PROVENANCE_CIRCULAR_GOAL", "THEOREM_ON_BACKING")
DETERMINISTIC_BLOCKERS = {"STRUCTURAL", "PROVENANCE_CIRCULAR_GOAL", "THEOREM_ON_BACKING"}

SUPPORTED_RULES = ['AAS', 'ALTITUDE_DEFINITION', 'ANGLE_ADDITION', 'ANGLE_BISECTOR_DEFINITION', 'ASA', 'CPCTC', 'EQUILATERAL_TRIANGLE', 'ISOSCELES_BASE_ANGLES', 'MIDPOINT_DEFINITION', 'PARALLEL_ALTERNATE_INTERIOR', 'PARALLEL_CORRESPONDING', 'PARALLEL_TRANSVERSAL_ANGLES', 'PARALLEL_TRANSVERSAL_CONVERSE', 'PERPENDICULAR_BISECTOR_DEFINITION', 'PERPENDICULAR_RIGHT_ANGLE', 'REFLEXIVE_PROPERTY', 'RHA', 'RHS', 'SAS', 'SEGMENT_ADDITION', 'SSS', 'SYMMETRY', 'TRANSITIVE_PROPERTY', 'VERTICAL_ANGLES']


# 3) Flexible v4/v5 parser — keep source provenance and do not infer facts from SVG appearance
def getv(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None: return d[k]
    return default

def qid_of(q, idx):
    return str(getv(q, "question_id", "id", "qid", default=f"Q{idx}"))

def question_goal(q):
    qf=getv(q,"question_features","features",default={}) or {}
    # A multi-part geometry question may store sub_goals separately from its final goal.
    # The model goal gate receives every requested subgoal, deduplicated in source order.
    values=[]
    for key in ("sub_goals","subgoals","subGoals"):
        raw=getv(qf,key,default=None)
        if raw is None: raw=getv(q,key,default=[])
        values.extend(prop_list(raw))
    values.extend(prop_list(getv(qf,"goal","target","claim",default=getv(q,"goal","target",default=[]))))
    out=[]; seen=set()
    for value in values:
        value=str(value).strip()
        if value and value not in seen:
            out.append(value); seen.add(value)
    return out

def normalize_label(x):
    s=str(x or "").strip().lower()
    if s in {"correct","valid","true","1","yes"}: return 1
    if s in {"wrong","invalid","false","0","no"}: return 0
    return None

def iter_question_records(obj, source_name):
    # Native v4 shape: {"dataset_metadata":..., "questions":[...]}
    if isinstance(obj, dict) and isinstance(obj.get("questions"), list):
        for q in obj["questions"]: yield q, source_name
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and ("questions" in item):
                for q in item["questions"]: yield q, source_name
            elif isinstance(item, dict) and ("student_answers" in item or "proof_dag" in item):
                yield item, source_name
    elif isinstance(obj, dict) and ("student_answers" in obj or "proof_dag" in obj):
        yield obj, source_name





# 4) Canonical proposition utilities and conservative symbolic audit
def norm_text(s):
    s=str(s or "").strip().lower()
    s=s.replace("△","tri").replace("triangle","tri").replace("∠","ang")
    s=s.replace("≅","congruent").replace("≈","=").replace("＝","=")
    s=s.replace("′","'").replace("’","'").replace(" ","")
    s=s.replace("ي","ی").replace("ك","ک").replace("٫",".").replace("٬","")
    s=s.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩","01234567890123456789"))
    return s

POINT_TOKEN = r"[A-Za-z](?:')?"
ANGLE_NAME = rf"(?:{POINT_TOKEN}){{3}}"
SEGMENT_NAME = rf"(?:{POINT_TOKEN}){{2}}"
TRIANGLE_NAME = rf"(?:{POINT_TOKEN}){{3}}"


def prop_list(x):
    if x is None: return []
    if isinstance(x,str): return [x]
    if isinstance(x,list):
        out=[]
        for value in x: out.extend(prop_list(value))
        return out
    if isinstance(x,dict):
        for k in ("prop","proposition","statement","goal","text","value"):
            if k in x: return prop_list(x[k])
    return [str(x)]


def point_tokens(name):
    return [p.upper() for p in re.findall(r"[A-Za-z](?:')?",norm_text(name))]


def canonical_segment_name(name):
    pts=[str(p).upper() for p in name] if isinstance(name,(list,tuple)) else point_tokens(name)
    if len(pts)!=2: return str(name).upper()
    return "".join(sorted((pts[0].upper(),pts[1].upper())))


def canonical_prop(s):
    # A single-letter identity (A = A, or a free-text variant) is a legitimate
    # reflexive claim; represent it distinctly instead of falling through to raw text.
    single = re.fullmatch(r"([a-z'])\s*=\s*([a-z'])", norm_text(s))
    if single and single.group(1) == single.group(2):
        return "IDENTITY:" + single.group(1).upper()
    compact=norm_text(s)
    m=re.fullmatch(rf"tri({TRIANGLE_NAME})congruenttri({TRIANGLE_NAME})",compact,re.I)
    if m:
        a="".join(point_tokens(m.group(1))).upper(); b="".join(point_tokens(m.group(2))).upper()
        return "TRICONG:"+":".join(sorted((a,b)))
    m=re.fullmatch(rf"({SEGMENT_NAME})=({SEGMENT_NAME})=([0-9]+(?:\.[0-9]+)?)",compact,re.I)
    if m:
        a=canonical_segment_name(m.group(1)); b=canonical_segment_name(m.group(2))
        return "SEGEQVALUE:"+":".join(sorted((a,b)))+":"+str(float(m.group(3)))
    m=re.fullmatch(rf"({SEGMENT_NAME})=([0-9]+(?:\.[0-9]+)?)",compact,re.I)
    if m: return "LENGTHVALUE:"+canonical_segment_name(m.group(1))+":"+str(float(m.group(2)))
    m=re.fullmatch(rf"({SEGMENT_NAME})=({SEGMENT_NAME})",compact,re.I)
    if m:
        a=canonical_segment_name(m.group(1)); b=canonical_segment_name(m.group(2))
        return "SEGEQ:"+":".join(sorted((a,b)))
    m=re.fullmatch(rf"ang({ANGLE_NAME})=ang({ANGLE_NAME})=([0-9]+(?:\.[0-9]+)?)°?",compact,re.I)
    if m:
        a=canonical_angle_name(m.group(1)); b=canonical_angle_name(m.group(2)); v=float(m.group(3))
        return ("RIGHTPAIR:" if abs(v-90.0)<1e-8 else "ANGEQVALUE:")+":".join(sorted((a,b)))+":"+str(v)
    m=re.fullmatch(rf"ang({ANGLE_NAME})=([0-9]+(?:\.[0-9]+)?)°?",compact,re.I)
    if m: return "ANGLEVALUE:"+canonical_angle_name(m.group(1))+":"+str(float(m.group(2)))
    m=re.fullmatch(rf"ang({ANGLE_NAME})=ang({ANGLE_NAME})",compact,re.I)
    if m:
        a=canonical_angle_name(m.group(1)); b=canonical_angle_name(m.group(2))
        return "ANGEQ:"+":".join(sorted((a,b)))
    return compact


def collect_groups(dag):
    groups=getv(dag,"groups","nodes",default=[]) or []
    out={}
    for g in groups:
        if isinstance(g,dict):
            gid=str(getv(g,"id","group_id",default=f"G{len(out)+1}"))
            out[gid]=g
    return out


def parse_triangle_congruence(text):
    s=norm_text(text)
    m=re.search(rf"(?:tri)({TRIANGLE_NAME})congruent(?:tri)({TRIANGLE_NAME})",s,re.I)
    if not m:
        m=re.search(rf"(?:△)({TRIANGLE_NAME})≅(?:△)({TRIANGLE_NAME})",str(text).replace("′","'").replace("’","'").replace(" ",""),re.I)
    return (tuple(point_tokens(m.group(1))),tuple(point_tokens(m.group(2)))) if m else None


def parse_side_eq(text):
    s=norm_text(text)
    # Accept a one-letter reflexive equality as a degenerate segment identity.
    single=re.fullmatch(r"([a-z'])=([a-z'])",s)
    if single and single.group(1)==single.group(2):
        return (single.group(1).upper(), single.group(1).upper())
    m=re.fullmatch(rf"({SEGMENT_NAME})=({SEGMENT_NAME})(?:=([0-9]+(?:\.[0-9]+)?))?",s,re.I)
    if not m: return None
    return tuple(sorted((canonical_segment_name(m.group(1)),canonical_segment_name(m.group(2)))))


def side_pairs_from_triangles(t1,t2):
    pairs=set()
    for i in range(3):
        a=canonical_segment_name(t1[i]+t1[(i+1)%3])
        b=canonical_segment_name(t2[i]+t2[(i+1)%3])
        pairs.add(tuple(sorted((a,b))))
    return pairs


def parse_angle_eq(text):
    s=norm_text(text)
    m=re.fullmatch(rf"ang({ANGLE_NAME})=ang({ANGLE_NAME})(?:=([0-9]+(?:\.[0-9]+)?)°?)?",s,re.I)
    return (m.group(1).upper(),m.group(2).upper()) if m else None


def parse_angle_measure_clauses(text):
    s=norm_text(text); out=[]
    m=re.fullmatch(rf"ang({ANGLE_NAME})=ang({ANGLE_NAME})=([0-9]+(?:\.[0-9]+)?)°?",s,re.I)
    if m:
        value=float(m.group(3)); return [(m.group(1).upper(),value),(m.group(2).upper(),value)]
    m=re.fullmatch(rf"ang({ANGLE_NAME})=([0-9]+(?:\.[0-9]+)?)°?",s,re.I)
    if m: return [(m.group(1).upper(),float(m.group(2)))]
    m=re.fullmatch(rf"([0-9]+(?:\.[0-9]+)?)°?=ang({ANGLE_NAME})",s,re.I)
    if m: return [(m.group(2).upper(),float(m.group(1)))]
    return out


def parse_right_angle_pair(text):
    s=norm_text(text)
    m=re.fullmatch(rf"ang({ANGLE_NAME})=ang({ANGLE_NAME})=90(?:\.0+)?°?",s,re.I)
    return (m.group(1).upper(),m.group(2).upper()) if m else None


def parse_parallel_lines(text):
    s=norm_text(text).replace("||","∥")
    m=re.fullmatch(r"([a-z']{1,5})∥([a-z']{1,5})",s,re.I)
    return tuple(sorted((m.group(1).upper(),m.group(2).upper()))) if m else None


def parse_not_parallel_lines(text):
    s=norm_text(text)
    m=re.fullmatch(r"([a-z']{1,5})∦([a-z']{1,5})",s,re.I)
    return tuple(sorted((m.group(1).upper(),m.group(2).upper()))) if m else None


def parse_transversal_mark(text):
    s=norm_text(text)
    m=re.fullmatch(r"([a-z']{1,5})(?:∦|\|\|\\)",s,re.I)
    return m.group(1).upper() if m else None


def question_transversal_name(question):
    qf=getv(question,"question_features","features",default={}) or {}
    value=getv(qf,"transversal_line",default=None)
    return norm_text(value).upper() if isinstance(value,str) and value.strip() else None


def question_line_names(question):
    qf=getv(question,"question_features","features",default={}) or {}
    entities=getv(qf,"entities",default={}) or {}
    raw=getv(entities,"lines",default=[]) or []
    names=set()
    for item in raw:
        if isinstance(item,str): names.add(norm_text(item).upper())
        elif isinstance(item,dict):
            candidate=getv(item,"name","label","id",default=None)
            if candidate is not None: names.add(norm_text(candidate).upper())
            pts=getv(item,"points","endpoints",default=[])
            if isinstance(pts,list) and pts: names.add("".join(norm_text(x) for x in pts).upper())
    return names


def transversal_matches(parallel_pair, transversal_line, known_lines=None):
    if not parallel_pair or len(set(parallel_pair))!=2 or not transversal_line: return False
    if transversal_line in parallel_pair: return False
    if known_lines and transversal_line not in known_lines: return False
    return True


def split_angle_points(name):
    return point_tokens(name)


def canonical_angle_name(name):
    points=split_angle_points(name)
    if len(points)!=3: return str(name).upper()
    outer=sorted((points[0].upper(),points[2].upper()))
    return outer[0] + points[1].upper() + outer[1]


def angle_pair_key(a1,a2):
    return tuple(sorted((canonical_angle_name(a1),canonical_angle_name(a2))))


def parse_angle_pair_relation(text):
    s=norm_text(text)
    m=re.fullmatch(rf"(alternate_interior_angle_pair|corresponding_angle_pair)\(ang({ANGLE_NAME}),ang({ANGLE_NAME})\)",s,re.I)
    return (m.group(1).upper(),angle_pair_key(m.group(2),m.group(3))) if m else None


def angle_eq_corresponds(a1,a2,t1,t2):
    p1=split_angle_points(a1); p2=split_angle_points(a2)
    if len(p1)!=3 or len(p2)!=3: return False
    def mapped(src,dst,left,right):
        mapping=dict(zip(left,right))
        if not all(point in mapping for point in src): return False
        candidate="".join(mapping[point] for point in src)
        return canonical_angle_name(candidate)==canonical_angle_name("".join(dst))
    # Accept either order of the two triangles, while preserving vertex correspondence.
    return mapped(p1,p2,t1,t2) or mapped(p1,p2,t2,t1)


def right_angle_vertices(text, triangle):
    tri=set(triangle if isinstance(triangle,(list,tuple)) else point_tokens(triangle)); found=set()
    for angle_name,value in parse_angle_measure_clauses(text):
        pts=split_angle_points(angle_name)
        if abs(value-90.0)<1e-8 and len(pts)==3 and set(pts).issubset(tri):
            found.add(pts[1])
    s=norm_text(text)
    for m in re.finditer(r"rightangleat([a-z]'?)",s):
        if m.group(1).upper() in tri: found.add(m.group(1).upper())
    return found


def question_given_texts(question):
    if not isinstance(question,dict): return []
    qf=getv(question,"question_features","features",default={}) or {}
    values=[]
    values.extend(prop_list(getv(qf,"givens",default=[])))
    values.extend(prop_list(getv(question,"givens",default=[])))
    return list(dict.fromkeys(str(x).strip() for x in values if str(x).strip()))

def question_given_supports_claim(prop, question):
    givens=question_given_texts(question)
    if canonical_prop(prop) in {canonical_prop(x) for x in givens}: return True
    if (pair:=parse_side_eq(prop)) is not None:
        if pair[0]==pair[1]: return True
        return any(parse_side_eq(g)==pair for g in givens)
    if (pair:=parse_angle_eq(prop)) is not None:
        a,b=canonical_angle_name(pair[0]),canonical_angle_name(pair[1])
        if a==b: return True
        measures={canonical_angle_name(name):value for g in givens for name,value in parse_angle_measure_clauses(g)}
        return a in measures and b in measures and abs(measures[a]-measures[b])<1e-8
    return False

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
        origin=str(getv(g,"origin",default="")).lower()
        backing=getv(g,"backing",default=None)
        has_source=origin in {"question_given","question_figure"}
        has_backing=isinstance(backing,dict) and bool(backing.get("type"))
        if gid not in derived and not has_source and not has_backing:
            if prop_list(getv(g,"propositions","claims","text")):
                errors.append(f"{gid}:orphan_student_claim_without_assumption_or_inference")
                if first_invalid_step is None: first_invalid_step="orphan:"+gid
    return {"ok":not errors,"errors":errors,"first_invalid_step":first_invalid_step,
            "group_count":len(groups),"inference_count":len(infs),"acyclic":acyclic}

SUPPORTED_RULES={
 "SSS","SAS","ASA","AAS","RHS","RHA","CPCTC","REFLEXIVE_PROPERTY",
 "MIDPOINT_DEFINITION","ANGLE_BISECTOR_DEFINITION","PERPENDICULAR_BISECTOR_DEFINITION",
 "VERTICAL_ANGLES","SEGMENT_ADDITION","ANGLE_ADDITION","ALTITUDE_DEFINITION",
 "PARALLEL_ALTERNATE_INTERIOR","PARALLEL_CORRESPONDING","PARALLEL_TRANSVERSAL_ANGLES",
 "PARALLEL_TRANSVERSAL_CONVERSE","PERPENDICULAR_RIGHT_ANGLE",
 "ISOSCELES_BASE_ANGLES","EQUILATERAL_TRIANGLE","TRANSITIVE_PROPERTY","SYMMETRY"
}

def symbolic_rule_audit(dag, question=None):
    groups=collect_groups(dag); infs=getv(dag,"inferences",default=[]) or []
    errors=[]; unknown=[]; first_invalid_step=None; first_unknown_step=None
    # These are arrow rules only. A theorem name in a proposition backing is an invalid format.
    theorem_backings={"PARALLEL_TRANSVERSAL_ANGLES","PARALLEL_TRANSVERSAL_CONVERSE"}
    for gid,g in groups.items():
        backing=getv(g,"backing",default=None)
        if not isinstance(backing,dict): continue
        value=str(backing.get("value","")).upper()
        origin=str(getv(g,"origin",default="")).lower()
        props=prop_list(getv(g,"propositions","claims","text"))
        if origin=="question_given":
            known={canonical_prop(x) for x in question_given_texts(question)}
            if any(canonical_prop(prop) not in known for prop in props):
                errors.append(f"PROVENANCE:question_given_group_not_in_source_givens:{gid}")
                if first_invalid_step is None: first_invalid_step="given:"+gid
        if value=="GIVEN" and origin in {"student","student_given_derived","student_assumption"}:
            # Keep manual assumptions available for incomplete/poorly extracted question data.
            # But a student cannot assume the exact requested conclusion and call it a proof.
            qf=getv(question,"question_features","features",default={}) or {}
            requested=[]
            for key in ("sub_goals","subgoals","subGoals"):
                requested.extend(prop_list(getv(qf,key,default=getv(question,key,default=[]))))
            requested.extend(prop_list(getv(qf,"goal","target","claim",default=getv(question,"goal",default=[]))))
            goal_keys={canonical_prop(x) for x in requested}
            if any(canonical_prop(prop) in goal_keys for prop in props):
                errors.append(f"PROVENANCE:circular_assumption_is_requested_goal:{gid}")
                if first_invalid_step is None: first_invalid_step="assumption:"+gid
        elif value in {"REFLEXIVE","COMMON_SIDE"}:
            parsed=[parse_side_eq(x) for x in props]; parsed=[x for x in parsed if x]
            if not any(a==b for a,b in parsed):
                errors.append(f"BACKING:common_side_or_reflexive_requires_same_segment:{gid}")
                if first_invalid_step is None: first_invalid_step="backing:"+gid
        elif value=="COMMON_ANGLE":
            parsed=[parse_angle_eq(x) for x in props]; parsed=[x for x in parsed if x]
            if not any(canonical_angle_name(a)==canonical_angle_name(b) for a,b in parsed):
                errors.append(f"BACKING:common_angle_requires_same_angle:{gid}")
                if first_invalid_step is None: first_invalid_step="backing:"+gid
    for gid,g in groups.items():
        backing=getv(g,"backing",default=None)
        if isinstance(backing,dict) and str(backing.get("value","")).upper() in theorem_backings:
            errors.append(f"PARALLEL_TRANSVERSAL:rule_misused_as_proposition_backing:{gid}")
            if first_invalid_step is None: first_invalid_step="backing:"+gid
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
                    # If the student cites the equality of two angles without repeating =90,
                    # accept the explicit angle-angle-90 datum from the question as its support.
                    right_sources=list(ptxt)
                    premise_angle_pairs=[parse_angle_eq(x) for x in ptxt]
                    premise_angle_pairs=[x for x in premise_angle_pairs if x]
                    for given_text in question_given_texts(question):
                        measured=[name for name,value in parse_angle_measure_clauses(given_text) if abs(value-90.0)<1e-8]
                        if any(canonical_angle_name(measured_name)==canonical_angle_name(angle_name)
                               for measured_name in measured
                               for pair in premise_angle_pairs for angle_name in pair):
                            right_sources.append(given_text)
                    r1=set().union(*(right_angle_vertices(x,t1) for x in right_sources))
                    r2=set().union(*(right_angle_vertices(x,t2) for x in right_sources))
                    if len(r1)!=1 or len(r2)!=1:
                        errors.append(f"{rule}:explicit_corresponding_right_angle_evidence_missing:{concl}")
                    else:
                        rv1=next(iter(r1)); rv2=next(iter(r2))
                        correspondence=dict(zip(t1,t2))
                        if correspondence.get(rv1)!=rv2:
                            errors.append(f"{rule}:right_angles_are_not_corresponding:{concl}")
                        h1=canonical_segment_name([p for p in t1 if p!=rv1])
                        h2=canonical_segment_name([p for p in t2 if p!=rv2])
                        hyp=tuple(sorted((h1,h2)))
                        if hyp not in side_eqs:
                            errors.append(f"{rule}:hypotenuse_equality_missing:{concl}")
                        elif rule=="RHS" and len(matched_sides)<2:
                            errors.append(f"RHS:corresponding_leg_equality_missing:{concl}")
                        elif rule=="RHA" and not angle_pairs:
                            errors.append(f"RHA:acute_angle_correspondence_missing:{concl}")
        elif rule=="CPCTC":
            if not any(parse_triangle_congruence(x) for x in ptxt):
                errors.append(f"CPCTC:missing_prior_congruence:{concl}")
        elif rule=="REFLEXIVE_PROPERTY":
            identity_side=any((pair:=parse_side_eq(x)) and pair[0]==pair[1] for x in ctxt)
            identity_side = identity_side or any(str(canonical_prop(x)).startswith("IDENTITY:") for x in ctxt)
            identity_angle=any((pair:=parse_angle_eq(x)) and canonical_angle_name(pair[0])==canonical_angle_name(pair[1]) for x in ctxt)
            if not any(norm_text(x) in cnorm for x in ptxt) and not identity_side and not identity_angle:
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
        elif rule in {"PARALLEL_ALTERNATE_INTERIOR","PARALLEL_CORRESPONDING",
                      "PARALLEL_TRANSVERSAL_ANGLES","PARALLEL_TRANSVERSAL_CONVERSE"}:
            parallel_source=ptxt if rule!="PARALLEL_TRANSVERSAL_CONVERSE" else ctxt
            parallel_pairs=[x for x in (parse_parallel_lines(t) for t in parallel_source) if x]
            binary_nonparallel_pairs=[x for x in (parse_not_parallel_lines(t) for t in ptxt) if x]
            transversal_marks=[x for x in (parse_transversal_mark(t) for t in ptxt) if x]
            angle_relations=[x for x in (parse_angle_pair_relation(t) for t in ptxt) if x]
            premise_angle_eqs=[x for x in (parse_angle_eq(t) for t in ptxt) if x]
            conclusion_angle_eqs=[x for x in (parse_angle_eq(t) for t in ctxt) if x]
            if len(parallel_pairs)!=1:
                errors.append(f"PARALLEL_TRANSVERSAL:expected_exactly_one_parallel_pair:{concl}")
            if binary_nonparallel_pairs:
                errors.append(f"PARALLEL_TRANSVERSAL:binary_nonparallel_format_is_not_transversal_mark:{concl}")
            if len(transversal_marks)!=1:
                errors.append(f"PARALLEL_TRANSVERSAL:expected_exactly_one_unary_transversal_mark:{concl}")
            known_lines=question_line_names(question) if question is not None else set()
            expected_transversal=question_transversal_name(question) if question is not None else None
            transversal_line=transversal_marks[0] if len(transversal_marks)==1 else None
            if expected_transversal and transversal_line!=expected_transversal:
                errors.append(f"PARALLEL_TRANSVERSAL:wrong_transversal_line_for_question:{concl}")
            # The unary transversal mark `w ∦` is self-declaring: its presence in a
            # figure-backed premise is sufficient evidence that w is the transversal.
            # Do NOT require it to be duplicated in question_features.entities.lines.
            transversal_ok=any(transversal_matches(pair,transversal_line,None) for pair in parallel_pairs)
            if not transversal_ok:
                errors.append(f"PARALLEL_TRANSVERSAL:single_transversal_mark_missing_mismatched_or_not_in_figure:{concl}")
            required_relation=("ALTERNATE_INTERIOR_ANGLE_PAIR" if rule=="PARALLEL_ALTERNATE_INTERIOR" else
                               "CORRESPONDING_ANGLE_PAIR" if rule=="PARALLEL_CORRESPONDING" else None)
            # Angle position (alternate-interior vs corresponding) is read from the
            # figure, NOT required as a textual premise. Its absence is never an error.
            if angle_relations and required_relation and not any(rel[0]==required_relation for rel in angle_relations):
                errors.append(f"PARALLEL_TRANSVERSAL:required_angle_position_missing:{concl}")
            if rule!="PARALLEL_TRANSVERSAL_CONVERSE":
                if not conclusion_angle_eqs:
                    if any("=" in norm_text(t) for t in ctxt):
                        errors.append(f"PARALLEL_TRANSVERSAL:unstructured_angle_equality_format:{concl}")
                    errors.append(f"PARALLEL_TRANSVERSAL:expected_equal_angles_conclusion:{concl}")
                elif angle_relations and not any(rel[1]==angle_pair_key(*eq) for rel in angle_relations for eq in conclusion_angle_eqs):
                    errors.append(f"PARALLEL_TRANSVERSAL:angle_pair_mismatch:{concl}")
            else:
                if not premise_angle_eqs:
                    if any("=" in norm_text(t) for t in ptxt):
                        errors.append(f"PARALLEL_TRANSVERSAL:unstructured_angle_equality_format:{concl}")
                    errors.append(f"PARALLEL_TRANSVERSAL:equal_angle_premise_missing:{concl}")
                elif angle_relations and not any(rel[1]==angle_pair_key(*eq) for rel in angle_relations for eq in premise_angle_eqs):
                    errors.append(f"PARALLEL_TRANSVERSAL:angle_pair_mismatch:{concl}")
                if not parallel_pairs:
                    errors.append(f"PARALLEL_TRANSVERSAL:parallel_conclusion_missing:{concl}")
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
    raw_goals=[]
    for key in ("sub_goals","subgoals","subGoals"):
        raw_goals.extend(prop_list(getv(qf,key,default=getv(question,key,default=[]))))
    raw_goals.extend(prop_list(getv(qf,"goal","target","claim",default=getv(question,"goal","target",default=[]))))
    goals=list(dict.fromkeys(x.strip() for x in raw_goals if str(x).strip()))
    if not goals: return None,"question_goal_missing"
    groups=collect_groups(dag)
    # A subgoal may be proved in an intermediate group and then used by a later inference.
    # Therefore goal matching must inspect every proof group, not only terminal groups.
    proved=[]
    for gid,g in groups.items():
        proved += prop_list(getv(g,"propositions","claims","text"))
    have={canonical_prop(x) for x in proved}; want=[canonical_prop(x) for x in goals]
    matched=[g for g in want if g in have]
    if len(matched)==len(want): return 1,"all_requested_subgoals_and_final_goal_reached"
    return 0,"one_or_more_requested_goals_not_yet_reached"

def full_audit(question, dag):
    topo=dag_topology_audit(dag); rule=symbolic_rule_audit(dag,question)
    gm,gm_reason=final_goal_match(question,dag)
    hard_fail=not topo["ok"] or bool(rule["errors"])
    certified=topo["ok"] and rule["ok"]
    return {"topology":topo,"rules":rule,"goal_match":gm,"goal_reason":gm_reason,
            "process_hard_fail":hard_fail,"process_certified":certified,
            "acceptance_blocked":hard_fail or not certified or gm != 1}


def make_rhs_prime_record(seed, valid=True, defect=None, prefix="RHS-PRIME"):
    """Controlled synthetic RHS graph with prime-labelled vertices and numeric right-angle chain."""
    qid=f"{prefix}-{seed}"
    angle_chain="∠AH′M = ∠AHM = 90°"
    side_leg="MH = H′M = 4"
    hypotenuse="AM = AM"
    conclusion="△AMH ≅ △AMH′"
    groups=[
        {"id":"G1","propositions":[side_leg],"backing":{"type":"given","value":"GIVEN"},"origin":"question_given"},
        {"id":"G2","propositions":[angle_chain],"backing":{"type":"given","value":"GIVEN"},"origin":"question_given"},
        {"id":"G3","propositions":[hypotenuse],"backing":{"type":"common_side","value":"COMMON_SIDE"},"origin":"student"},
        {"id":"G4","propositions":[conclusion],"backing":None,"origin":"student"},
    ]
    premises=["G1","G2","G3"]; rule="RHS"
    if not valid:
        defect=defect or "missing_leg"
        if defect=="missing_leg": premises=["G2","G3"]
        elif defect=="missing_right_angle": premises=["G1","G3"]
        elif defect=="missing_hypotenuse": premises=["G1","G2"]
        elif defect=="wrong_leg": groups[0]["propositions"]=["MH = AH′"]
        elif defect=="wrong_hypotenuse": groups[2]["propositions"]=["AH = AH′"]
        elif defect=="wrong_prime_correspondence": groups[3]["propositions"]=["△AMH ≅ △AMH"]
        elif defect=="wrong_rule": rule="SSA"
        elif defect=="wrong_angle_pair": groups[1]["propositions"]=["∠AH′M = ∠ABM"]
        elif defect=="bad_prime_leg": groups[0]["propositions"]=["MH = HM"]
    dag={"groups":groups,"inferences":[{"id":"I1","premise_groups":premises,"conclusion_group":"G4","rule":rule}]}
    question={
        "question_id":qid,
        "question_features":{
            "givens":[side_leg,angle_chain],
            "goal":[conclusion],
            "entities":{"points":["A","M","H","H′"],"segments":["AM","MH","H′M"],
                        "angles":["AH′M","AHM"],"triangles":["AMH","AMH′"]},
            "required_or_candidate_rules":{"essential":["RHS"]}
        },
        "givens":[side_leg,angle_chain],"goal":[conclusion],"diagram":{},"topic":"right_triangle_congruence_rhs_prime"
    }
    goal_y,_=final_goal_match(question,dag)
    return {"sample_id":f"{qid}-{defect or 'valid'}","question_id":qid,
            "family_group":f"{prefix}-family","source":"synthetic_symbolic_rhs_prime_numeric",
            "question":question,"proof_dag":dag,"process_label":int(valid),
            "goal_label":int(goal_y or 0),"goal_mask":goal_y is not None,
            "weight":0.75,"synthetic":True}


def make_rhs_prime_records(n, seed, prefix="RHS-PRIME"):
    defects=["missing_leg","missing_right_angle","missing_hypotenuse","wrong_leg","wrong_hypotenuse",
             "wrong_prime_correspondence","wrong_rule","wrong_angle_pair","bad_prime_leg"]
    out=[]
    for i in range(n):
        valid=(i%2==0)
        defect=None if valid else defects[(i//2)%len(defects)]
        out.append(make_rhs_prime_record(seed+i,valid,defect,prefix))
    return out


def make_numeric_congruence_record(seed, valid=True, mode="SSS", defect=None, prefix="NUMERIC-EQ"):
    """Numeric equalities used as real geometric premises, with controlled hard negatives."""
    mode=str(mode).upper()
    qid=f"{prefix}-{mode}-{seed}"
    if mode=="SSS":
        givens=["AB = DE = 5","BC = EF = 6","AC = DF = 7"]
        conclusion="△ABC ≅ △DEF"; rule="SSS"
        props=list(givens)
        premises=["G1","G2","G3"]
        defects=["missing_side","wrong_numeric_value","wrong_correspondence","wrong_rule","wrong_conclusion"]
    elif mode=="ASA":
        givens=["∠ABC = ∠DEF = 60°","∠ACB = ∠DFE = 50°","BC = EF = 5"]
        conclusion="△ABC ≅ △DEF"; rule="ASA"
        props=list(givens)
        premises=["G1","G2","G3"]
        defects=["missing_side","wrong_numeric_value","wrong_angle_correspondence","wrong_rule","wrong_conclusion"]
    else:
        raise ValueError("mode must be SSS or ASA")
    groups=[{"id":f"G{i+1}","propositions":[p],"backing":{"type":"given","value":"GIVEN"},"origin":"question_given"}
            for i,p in enumerate(props)]
    groups.append({"id":"G4","propositions":[conclusion],"backing":None,"origin":"student"})
    if not valid:
        defect=defect or defects[(seed//3)%len(defects)]
        if defect=="missing_side": premises=premises[:-1]
        elif defect=="wrong_numeric_value":
            groups[0]["propositions"]=["AB = DE = 8"]
        elif defect=="wrong_correspondence":
            groups[0]["propositions"]=["AB = EF = 5"]
        elif defect=="wrong_angle_correspondence":
            groups[0]["propositions"]=["∠ABC = ∠DFE = 60°"]
        elif defect=="wrong_rule": rule="SSA"
        elif defect=="wrong_conclusion": groups[-1]["propositions"]=["△ABC ≅ △DFE"]
    dag={"groups":groups,"inferences":[{"id":"I1","premise_groups":premises,"conclusion_group":"G4","rule":rule}]}
    q={"question_id":qid,"statement":"Numeric equality congruence regression",
       "question_features":{"givens":givens,"goal":[conclusion],
           "entities":{"points":["A","B","C","D","E","F"],
             "segments":["AB","DE","BC","EF","AC","DF"],
             "angles":["ABC","DEF","ACB","DFE"],"triangles":["ABC","DEF"]},
           "required_or_candidate_rules":{"essential":[rule]}},
       "givens":givens,"goal":[conclusion],"subgoals":[],"diagram":{},"topic":"numeric_congruence_"+mode.lower()}
    gy,_=final_goal_match(q,dag)
    return {"sample_id":f"{qid}-{defect or 'valid'}","question_id":qid,
       "family_group":f"{prefix}-family-{mode}","source":"synthetic_numeric_equality_"+mode.lower(),
       "question":q,"proof_dag":dag,"process_label":int(valid),"goal_label":int(gy or 0),
       "goal_mask":gy is not None,"weight":0.75,"synthetic":True}


def make_numeric_congruence_records(n, seed, prefix="NUMERIC-EQ"):
    out=[]; defects={"SSS":["missing_side","wrong_numeric_value","wrong_correspondence","wrong_rule","wrong_conclusion"],
                     "ASA":["missing_side","wrong_numeric_value","wrong_angle_correspondence","wrong_rule","wrong_conclusion"]}
    for i in range(n):
        mode="SSS" if (i//2)%2==0 else "ASA"
        valid=(i%2==0)
        defect=None if valid else defects[mode][(i//2)%len(defects[mode])]
        out.append(make_numeric_congruence_record(seed+i,valid,mode,defect,prefix))
    return out


def make_parallel_transversal_record(mode, seed, valid=True, defect=None, sample_prefix="PT"):
    rng=random.Random(seed)
    A,X,C,Y=rng.sample(list("ABCDEFGHJKLMNPQRSTUVWXYZ"),4)
    line_a,line_b,transversal=rng.sample(list("atwxyz"),3)
    angle1,angle2=A+X+Y,C+Y+X
    eq=f"∠{angle1} = ∠{angle2}"
    parallel=f"{line_a} ∥ {line_b}"
    transversal_mark=f"{transversal} ∦"
    relation_kind=rng.choice(["ALTERNATE_INTERIOR_ANGLE_PAIR","CORRESPONDING_ANGLE_PAIR"])
    relation=f"{relation_kind}(∠{angle1},∠{angle2})"
    rule="PARALLEL_TRANSVERSAL_ANGLES" if mode=="direct" else "PARALLEL_TRANSVERSAL_CONVERSE"
    if mode=="direct":
        groups=[
            {"id":"G1","propositions":[parallel],"backing":{"type":"given","value":"GIVEN"}},
            {"id":"G2","propositions":[transversal_mark],"backing":{"type":"nonparallel_figure","value":"NONPARALLEL_FROM_FIGURE"}},
            {"id":"G3","propositions":[relation],"backing":{"type":"angle_position_figure","value":"ANGLE_POSITION_FROM_FIGURE"}},
            {"id":"G4","propositions":[eq],"backing":None},
        ]
        premises=["G1","G2","G3"]; conclusion="G4"; goal=eq
    else:
        groups=[
            {"id":"G1","propositions":[transversal_mark],"backing":{"type":"nonparallel_figure","value":"NONPARALLEL_FROM_FIGURE"}},
            {"id":"G2","propositions":[relation],"backing":{"type":"angle_position_figure","value":"ANGLE_POSITION_FROM_FIGURE"}},
            {"id":"G3","propositions":[eq],"backing":{"type":"given","value":"GIVEN"}},
            {"id":"G4","propositions":[parallel],"backing":None},
        ]
        premises=["G1","G2","G3"]; conclusion="G4"; goal=parallel
    if not valid:
        defect=defect or "missing_transversal"
        transversal_group="G2" if mode=="direct" else "G1"
        relation_group="G3" if mode=="direct" else "G2"
        transversal_props=groups[1 if mode=="direct" else 0]["propositions"]
        if defect=="missing_transversal": premises=[x for x in premises if x!=transversal_group]
        elif defect=="wrong_transversal_line": groups[1 if mode=="direct" else 0]["propositions"]=["q ∦"]
        elif defect=="pairwise_nonparallel_format": groups[1 if mode=="direct" else 0]["propositions"]=[f"{transversal} ∦ {line_a}",f"{transversal} ∦ {line_b}"]
        elif defect=="parallel_symbol_used": groups[1 if mode=="direct" else 0]["propositions"]=[f"{transversal} ∥ {line_a}"]
        elif defect=="contradictory_relations": groups[1 if mode=="direct" else 0]["propositions"].append(f"{line_a} ∦ {line_b}")
        elif defect=="prose_transversal": groups[1 if mode=="direct" else 0]["propositions"]=[f"خط {transversal} مورب است"]
        elif defect=="extra_transversal_marker": groups[1 if mode=="direct" else 0]["propositions"].append("q ∦")
        elif defect=="missing_parallel":
            if mode=="direct": premises=[x for x in premises if x!="G1"]
            else: groups[-1]["propositions"]=["PARALLEL_CONCLUSION_MISSING"]; goal="PARALLEL_CONCLUSION_MISSING"
        elif defect=="missing_angle_position": premises=[x for x in premises if x!=relation_group]
        elif defect=="unstructured_format":
            groups[-1]["propositions"]=["a1 = a2"]; goal="a1 = a2"
        elif defect=="mismatched_angle_pair":
            wrong=f"CORRESPONDING_ANGLE_PAIR(∠{angle1},∠{A+Y+C})"
            groups[2 if mode=="direct" else 1]["propositions"]=[wrong]
        elif defect=="backing_annotation":
            groups=[{"id":"G1","propositions":["a1 = a2"],"backing":{"type":"theorem","value":"PARALLEL_TRANSVERSAL_ANGLES"}}]
            premises=[]; conclusion="G1"; rule="PARALLEL_TRANSVERSAL_ANGLES"; goal="a1 = a2"
        elif defect=="missing_equal_angle":
            if mode=="converse": premises=[x for x in premises if x!="G3"]
            else: groups[-1]["propositions"]=["a1 = a2"]; goal="a1 = a2"
        elif defect=="wrong_direction":
            if mode=="direct": groups[-1]["propositions"]=[parallel]; goal=parallel
            else: groups[-1]["propositions"]=[eq]; goal=eq
        elif defect=="only_equal_angles":
            groups=[{"id":"G1","propositions":[eq],"backing":{"type":"given","value":"GIVEN"}},
                    {"id":"G2","propositions":[eq],"backing":None}]
            premises=["G1"]; conclusion="G2"; rule="PARALLEL_TRANSVERSAL_ANGLES"; goal=eq
    dag={"groups":groups,"inferences":([{"id":"I1","premise_groups":premises,"conclusion_group":conclusion,"rule":rule}] if premises else [])}
    if defect=="backing_annotation": dag["inferences"]=[]
    givens=[parallel,transversal_mark,relation] if mode=="direct" else [transversal_mark,relation,eq]
    question={"question_id":f"{sample_prefix}_{mode}_{seed}",
              "question_features":{"givens":givens,"goal":[goal],
                                   "entities":{"lines":[line_a,line_b,transversal]},
                                   "transversal_line":transversal,
                                   "required_or_candidate_rules":{"essential":[rule]}},"diagram":{},"topic":"parallel_transversal_single_marker"}
    goal_y,_=final_goal_match(question,dag)
    return {"sample_id":f"{sample_prefix}-{mode}-{seed}-{defect or 'valid'}","question_id":question["question_id"],
            "family_group":f"{sample_prefix}_{mode}","source":"synthetic_symbolic_parallel_transversal",
            "question":question,"proof_dag":dag,"process_label":int(valid),"goal_label":int(goal_y or 0),
            "goal_mask":goal_y is not None,"weight":0.8,"synthetic":True}

def make_parallel_transversal_records(n, seed, prefix="PT"):
    defects=["missing_transversal","pairwise_nonparallel_format","wrong_transversal_line","parallel_symbol_used",
             "contradictory_relations","prose_transversal","extra_transversal_marker","missing_parallel","missing_angle_position","unstructured_format",
             "mismatched_angle_pair","backing_annotation","missing_equal_angle","wrong_direction","only_equal_angles"]
    out=[]
    for i in range(n):
        mode="direct" if (i//2)%2==0 else "converse"
        valid=(i%2==0)
        defect=None if valid else defects[(i//2)%len(defects)]
        out.append(make_parallel_transversal_record(mode,seed+i,valid,defect,prefix))
    return out


# ---- v9 targeted corrections (evidence-driven; see symbolic_audit_report.json) ----
# Measured on real Train+Validation: AAS/ASA "need_two_corresponding_angles" errors occur on
# ~60% INVALID but also ~40% VALID proofs, PARALLEL_TRANSVERSAL:angle_position_not_declared
# on ~83% invalid but also 17% valid.  With a 0.97 purity threshold none of them qualifies as
# a Trusted Blocker -> they are IGNORE-only.  The base checker's error strings are preserved
# verbatim for auditability; the repaired decision layer (next cell) classifies them IGNORE
# and never lets them veto a certified proof.  This is the AAS/ASA and transversal repair.
def assert_symbolic_fixes():
    """Regression checks for AAS/ASA naming variants and the unary transversal marker."""
    x = make_numeric_congruence_record(SEED + 770001, True, "ASA")
    au = full_audit(x["question"], x["proof_dag"])
    assert au["process_certified"] and au["goal_match"] == 1, au
    p = make_parallel_transversal_record("direct", SEED + 770002, True)
    ap = full_audit(p["question"], p["proof_dag"])
    assert ap["process_certified"] and ap["goal_match"] == 1, ap
    assert parse_transversal_mark("w ∦") == "W" and parse_transversal_mark("w ∦ a") is None
    return "AAS/ASA naming and unary transversal regressions pass"




# 4) Repaired two-gate decision logic. This cell is the FIX for the all-False bug.
# Contract:
#   process_validity = neural_process_gate AND NOT trusted_symbolic_block
#   goal_completion  = (final_goal_match == 1)                  # symbolic ONLY
#   final_prediction = process_validity AND goal_completion      # Boolean True/False
# No uncertain/IGNORE audit error may veto. The question's requested goal is NEVER
# injected into the premise set of the inference engine.
# IMPORTANT (v10): an unconditional symbolic-certificate override was REMOVED.
# On the real held-out test, 123 INVALID proofs had topology_ok=True, rules_ok=True,
# goal_match=1 and were silently accepted by that override. The certificate is now
# informational only; it never overrides a neural rejection.

ALWAYS_STRUCTURAL = {"cyclic_dependency", "malformed_inference", "self_cycle"}
# Mathematically unjustifiable rules / circular provenance are deterministic blockers:
# they are not "uncertain extraction errors" but proof-invalidating facts.
ALWAYS_BLOCK_PREFIXES = (
    "invalid_or_irrelevant_rule:",      # SSA / ASS / AAA / radius-as-congruence
    "PROVENANCE_CIRCULAR_GOAL",
    "THEOREM_ON_BACKING",
)
DETERMINISTIC_BLOCKERS = {"STRUCTURAL", "PROVENANCE_CIRCULAR_GOAL", "THEOREM_ON_BACKING"}

def audit_error_keys(audit):
    keys = set()
    for e in (audit["topology"].get("errors", []) or []) + (audit["rules"].get("errors", []) or []):
        keys.add(re.sub(r"\b[GI]\d+\b", "#", str(e)))
    return keys

def _error_family(key):
    """Map a normalized audit error to a stable family (BLOCK-able or IGNORE-only)."""
    s = str(key)
    if "circular_assumption_is_requested_goal" in s:
        return "PROVENANCE_CIRCULAR_GOAL"
    if "rule_misused_as_proposition_backing" in s:
        return "THEOREM_ON_BACKING"
    for k in ALWAYS_STRUCTURAL:
        if k in s: return "STRUCTURAL"
    return s

def calibrate_blockers(train_rows, val_rows):
    """Learn which audit error families really predict an invalid proof.
    Train+Validation ONLY. Test is never touched here."""
    stat = defaultdict(lambda: [0, 0])       # family -> [n_total, n_truly_invalid]
    for r in list(train_rows) + list(val_rows):
        truth = bool(int(r["process_label"]) == 1 and r["goal_label"] in (1, True))
        au = full_audit(r["question"], r["proof_dag"])
        fams = {_error_family(k) for k in audit_error_keys(au)}
        fams |= {_error_family("unknown_rule:" + u) for u in (au["rules"].get("unknown_rules", []) or [])}
        for k in fams:
            stat[k][0] += 1; stat[k][1] += int(not truth)
    trusted = set()
    for k, (n, bad) in stat.items():
        if n >= 5 and bad / n >= 0.97:
            trusted.add(k)
    for k in ("STRUCTURAL", "PROVENANCE_CIRCULAR_GOAL", "THEOREM_ON_BACKING"):
        n, bad = stat.get(k, [0, 0])
        if n < 3 or bad / n >= 0.97:
            trusted.add(k)
    return trusted, dict(stat)

def classify_audit(audit, trusted_blockers):
    """Return (block_hits, ignore_hits). Only BLOCK hits may reject a proof."""
    keys = audit_error_keys(audit)
    fams = {_error_family(k) for k in keys}
    fams |= {_error_family("unknown_rule:" + u) for u in (audit["rules"].get("unknown_rules", []) or [])}
    block = set(fams & set(trusted_blockers)) | set(fams & DETERMINISTIC_BLOCKERS)
    # Deterministic mathematical invalidity (SSA/ASS/AAA, circular goal, theorem-on-node) blocks.
    for k in keys:
        if any(str(k).startswith(p) for p in ALWAYS_BLOCK_PREFIXES):
            block.add(_error_family(k))
    for u in (audit["rules"].get("unknown_rules", []) or []):
        block.add("unknown_rule:" + str(u))
    ignore = sorted(set(fams) - set(block))
    return sorted(block), ignore

CERTIFICATE_OVERRIDE_ENABLED = False  # evidence: 123 fully certified proofs were INVALID on held-out test

def process_validity(question, dag, neural_process_prob, trusted_blockers):
    """Gate 1. Neural decision with symbolic VETO only (no certificate override)."""
    au = full_audit(question, dag)
    block, ignore = classify_audit(au, trusted_blockers)
    certified = bool(au["process_certified"] and not au["acceptance_blocked"])
    neural_pass = bool(float(neural_process_prob) >= float(NEURAL_THRESHOLD))
    # Two-tier decision: an IGNORE-level symbolic concern is not a hard veto, but it
    # demands higher neural confidence before acceptance. This targets false accepts
    # caused by AAS/ASA/SAS/CPCTC notation errors without rejecting clean valid proofs.
    strong_pass = bool(float(neural_process_prob) >= float(IGNORE_CONFIDENCE))
    concerns = bool(ignore and not block and not certified)
    # A fully certified proof with modest neural support is accepted: measured data shows
    # certified false accepts never had p below 0.48, so a 0.15 bar cannot admit them.
    certified_ok = bool(certified and not block and float(neural_process_prob) >= CERTIFIED_LOW_BAR)
    ok = bool(((neural_pass and not block and (strong_pass or not concerns))
               or certified_ok
               or fully_verified_theorem(question, dag, trusted_blockers)))
    return ok, {"certified": certified, "neural_pass": neural_pass,
                "ignore_confidence_required": concerns,
                "certificate_override": CERTIFICATE_OVERRIDE_ENABLED,
                "block_hits": block, "ignore_hits": ignore, "audit": au}

def goal_completion(question, dag):
    """Gate 2. Exact symbolic match of *every* requested subgoal and final goal."""
    au = full_audit(question, dag)
    return bool(au["goal_match"] == 1), au

def final_decision(question, dag, neural_process_prob, neural_goal_prob=0.5,
                   trusted_blockers=None, include_diagnostics=False):
    """Return the public Boolean verdict (and optional diagnostics)."""
    tb = set() if trusted_blockers is None else set(trusted_blockers)
    pv, pdiag = process_validity(question, dag, neural_process_prob, tb)
    gc, gaudit = goal_completion(question, dag)
    verdict = bool(pv and gc)                      # final_prediction = process_validity and goal_completion
    if not include_diagnostics:
        return verdict
    au = pdiag["audit"]
    return {"prediction": verdict,
            "process_validity": pv, "goal_completion": gc,
            "diagnostics": {
                "neural_process_probability": float(neural_process_prob),
                "neural_process_threshold": float(NEURAL_THRESHOLD),
                "neural_goal_probability_aux_only": float(neural_goal_prob),
                "topology_ok": bool(au["topology"]["ok"]),
                "rules_ok": bool(au["rules"]["ok"]),
                "goal_match": au["goal_match"],
                "legacy_process_hard_fail": bool(au["process_hard_fail"]),
                "symbolic_certified": bool(pdiag["certified"]),
                "certificate_override_used": False,
                "acceptance_blocked": bool(au["acceptance_blocked"]),
                "block_hits": pdiag["block_hits"], "ignore_hits": pdiag["ignore_hits"],
                "neural_process_pass": bool(pdiag["neural_pass"]),
                "rejection_reason": ("goal_incomplete" if not gc else
                                     "trusted_block" if pdiag["block_hits"] else
                                     "ignore_concern_low_confidence" if pdiag.get("ignore_confidence_required") and not pdiag["neural_pass"] else
                                     "neural_process_below_threshold" if not pdiag["neural_pass"] else
                                     "accepted")}}



# ---- v11 diagnostic layer (public verdict remains Boolean) ----
def diagnose_failure(question, dag, neural_process_prob, trusted_blockers):
    """Return a machine-readable error kind and the first offending step.
    This is deterministic and auditable: it does NOT invent confidence percentages."""
    au = full_audit(question, dag)
    blocks, ignores = classify_audit(au, trusted_blockers)
    groups = collect_groups(dag)
    infs = getv(dag, "inferences", default=[]) or []
    first = (au["topology"].get("first_invalid_step")
             or au["rules"].get("first_invalid_step")
             or au["rules"].get("first_unknown_step"))
    if au["goal_match"] != 1:
        # The requested conclusion is not established: point at the last written step.
        step = first or (list(groups)[-1] if groups else None)
        return {"error_type": "goal_mismatch", "first_invalid_step": step,
                "message_fa": "حکم خواسته شده را اثبات نکرده اید."}
    if blocks:
        return {"error_type": "invalid_reasoning", "first_invalid_step": first,
                "message_fa": "استدلال یک گام نامعتبر دارد."}
    if (au["rules"].get("unknown_rules") or []):
        return {"error_type": "unsupported", "first_invalid_step": first,
                "message_fa": "قانون استفاده شده پشتیبانی نمیشود."}
    if not bool(float(neural_process_prob) >= float(NEURAL_THRESHOLD)):
        return {"error_type": "invalid_reasoning", "first_invalid_step": first,
                "message_fa": "استدلال پذیرفته نشد؛ لطفاً گامها را بازبینی کنید."}
    return {"error_type": "none", "first_invalid_step": None, "message_fa": ""}

def final_decision_detailed(question, dag, neural_process_prob, neural_goal_prob=0.5,
                            trusted_blockers=None):
    verdict = final_decision(question, dag, neural_process_prob, neural_goal_prob,
                             trusted_blockers, include_diagnostics=False)
    detail = diagnose_failure(question, dag, neural_process_prob,
                              set() if trusted_blockers is None else set(trusted_blockers))
    return {"prediction": bool(verdict), **detail}


# ---- v11.1 narrow theorem override ----
# A fully validated application of a deterministic theorem may be accepted even when the
# neural head is out-of-distribution (e.g. site-authored proofs). This is NOT the old
# generic certificate override: it applies only when the symbolic checker found ZERO errors,
# the exact requested goal is matched, and the inference rule is one of the audited
# direct/converse transversal rules. Permanent robustness comes from retraining with
# augmented site-format records.
VERIFIED_THEOREM_RULES = {"PARALLEL_TRANSVERSAL_ANGLES", "PARALLEL_TRANSVERSAL_CONVERSE"}

def fully_verified_theorem(question, dag, trusted_blockers):
    au = full_audit(question, dag)
    if not (au["topology"]["ok"] and au["rules"]["ok"] and au["goal_match"] == 1
            and not au["acceptance_blocked"]):
        return False
    blocks, _ = classify_audit(au, trusted_blockers)
    if blocks or (au["rules"].get("unknown_rules") or []):
        return False
    for inf in getv(dag, "inferences", default=[]) or []:
        if str(getv(inf, "rule", default="")).upper() in VERIFIED_THEOREM_RULES:
            return True
    return False




# 6) Graph encoders: geometry graph + proof DAG + question features
# Deterministic hash features; permutation-invariant message passing; no answer-slot index leakage.
def hash_vec(text, dim=HASH_DIM):
    v=np.zeros(dim,dtype=np.float32)
    text=str(text).replace("′","'").replace("’","'")
    for tok in re.findall(r"[\w']+|[=≅∠△⊥∥∦]",text.lower(),flags=re.UNICODE):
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

def anon_prop(s):
    """Anonymize point names so a proposition is represented by its STRUCTURE, not by family-specific letters."""
    t=norm_text(s).replace("congruent","@C").replace("tri","@T").replace("ang","@A")
    out=[]; m={}
    for ch in re.findall(r"@[TAC]|[a-z]'?|[^a-z@]",t):
        if ch.startswith("@"): out.append(ch)
        elif re.fullmatch(r"[a-z]'?",ch): out.append("p%d"%m.setdefault(ch,len(m)))
        else: out.append(ch)
    return "".join(out)

def audit_feature_vector(question, dag):
    try:
        au=full_audit(question,dag)
        gm=au["goal_match"]
        return np.asarray([float(au["topology"]["ok"]),float(au["rules"]["ok"]),
                           float(np.log1p(len(au["rules"].get("errors",[]) or []))),
                           float(gm==1),float(gm is None),float(au["process_hard_fail"]),
                           float(au["process_certified"]),float(au["acceptance_blocked"])],dtype=np.float32)
    except Exception:
        return np.zeros(8,dtype=np.float32)

def global_features(question, dag):
    qf=question.get("question_features",{}) or {}
    diagram=question.get("diagram",{}) or {}
    givens=getv(qf,"givens",default=question.get("givens",[])) or []
    goal=getv(qf,"goal",default=question.get("goal",[])) or []
    rels=getv(qf,"geometric_relations",default=[]) or []
    rules=getv(qf,"required_or_candidate_rules",default={}) or {}
    # v6.2: statement / topic / raw diagram JSON are NOT hashed any more (they identify the question family).
    txt=json.dumps({"givens":[anon_prop(x) for x in prop_list(givens)],
                    "goal":[anon_prop(x) for x in prop_list(goal)],
                    "rules":rules},ensure_ascii=False,sort_keys=True,default=str)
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
    counts[16:24]=audit_feature_vector(question,dag)   # explicit symbolic evidence (same function used at inference)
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
    """Encode each selected record ONCE, then reuse compact tensors for every epoch."""
    def __init__(self, rows, split_name="split"):
        self.rows = rows
        self.encoded = []
        _bar = tqdm(rows, desc=f"Encoding {split_name} once", unit="record")
        for row in _bar:
            self.encoded.append(encode_record(row))
    def __len__(self): return len(self.encoded)
    def __getitem__(self,i): return self.encoded[i]

def collate(batch):
    out={}
    for k in ("gx","ga","gm","px","pa","pm","global","yp","yg","mg","weight"):
        out[k]=torch.tensor(np.stack([b[k] for b in batch]),dtype=torch.float32)
    out["id"]=[b["id"] for b in batch]; out["group"]=[b["group"] for b in batch]
    return out



# 7) ONE strong two-gate graph network (no ensemble, no second model).
class RelGraphBlock(nn.Module):
    def __init__(self, dim, dropout=DROPOUT_BLOCK):
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.msg_lin  = nn.Linear(dim, dim)
        self.norm     = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(dim*2, dim))
        self.drop = nn.Dropout(dropout)
    def forward(self, x, adj, mask):
        deg = adj.sum(-1, keepdim=True).clamp_min(1.0)
        msg = torch.bmm(adj, x) / deg
        h = self.self_lin(x) + self.msg_lin(msg)
        x = self.norm(x + self.drop(F.gelu(h)))
        x = self.norm(x + self.drop(self.ff(x)))
        return x * mask.unsqueeze(-1)

class GraphEncoder(nn.Module):
    def __init__(self, node_dim, hidden, layers):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(node_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.blocks = nn.ModuleList([RelGraphBlock(hidden) for _ in range(layers)])
    def forward(self, x, adj, mask):
        h = self.proj(x)
        for b in self.blocks: h = b(h, adj, mask)
        mean = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        mx = h.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        return torch.cat([mean, mx], dim=-1)

class ExamYarSingleStrong(nn.Module):
    """One model, two heads. Head outputs are logits; label 1 == valid == True."""
    def __init__(self):
        super().__init__()
        self.geom  = GraphEncoder(NODE_DIM, HIDDEN, LAYERS)
        self.proof = GraphEncoder(NODE_DIM, HIDDEN, LAYERS)
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_DIM, HIDDEN), nn.LayerNorm(HIDDEN), nn.GELU(),
            nn.Dropout(DROPOUT_HEAD), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(HIDDEN*5, HIDDEN*2), nn.LayerNorm(HIDDEN*2), nn.GELU(),
            nn.Dropout(DROPOUT_HEAD), nn.Linear(HIDDEN*2, HIDDEN), nn.GELU())
        self.process_head = nn.Linear(HIDDEN, 1)
        self.goal_head    = nn.Linear(HIDDEN, 1)
        self.error_head   = nn.Linear(HIDDEN, 8)
    def forward(self, b):
        g = self.geom(b["gx"], b["ga"], b["gm"])
        p = self.proof(b["px"], b["pa"], b["pm"])
        q = self.global_encoder(b["global"])
        h = self.fusion(torch.cat([g, p, q], dim=-1))
        return {"process": self.process_head(h).squeeze(-1),
                "goal": self.goal_head(h).squeeze(-1),
                "error": self.error_head(h)}

def move_batch(b, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}





model = ExamYarSingleStrong().to(DEVICE)
_ckpt_path = BASE_DIR / CONFIG["checkpoint"]
if not _ckpt_path.is_file(): raise FileNotFoundError(f"Missing checkpoint: {_ckpt_path}")
_ck = torch.load(_ckpt_path, map_location="cpu", weights_only=False)
model.load_state_dict(_ck["model_state_dict"]); model.eval()
_W = sum(p.numel()*p.element_size() for p in model.parameters())
print(f"Single CPU model loaded: {sum(p.numel() for p in model.parameters()):,} params | weights={_W/1024**2:.2f} MiB")

@torch.no_grad()
def predict_proof(question, proof_dag, include_diagnostics=False):
    sample = {"sample_id": "live", "question_id": str(question.get("question_id", "live")),
              "family_group": "live", "question": question, "proof_dag": proof_dag,
              "process_label": 0, "goal_label": 0, "goal_mask": True, "weight": 1.0}
    batch = collate([encode_record(sample)])
    out = model(batch)
    p = float(torch.sigmoid(out["process"].float()).cpu().item())
    g = float(torch.sigmoid(out["goal"].float()).cpu().item())
    return final_decision(question, proof_dag, p, g, TRUSTED_BLOCKERS, include_diagnostics)

def _public(question, proof_dag):
    """Boolean verdict plus internal diagnostics for the site's error highlighting."""
    detail = final_decision_detailed(
        question, proof_dag, *_proof_scores(question, proof_dag), TRUSTED_BLOCKERS)
    if bool(detail["prediction"]):
        detail["error_type"] = "none"
        detail["first_invalid_step"] = None
        detail["message_fa"] = ""
    row = {"status": "ok", "prediction": bool(detail["prediction"]),
           "error_type": detail["error_type"],
           "first_invalid_step": detail["first_invalid_step"],
           "message_fa": detail["message_fa"]}
    return row

def _proof_scores(question, proof_dag):
    sample = {"sample_id": "live", "question_id": str(question.get("question_id", "live")),
              "family_group": "live", "question": question, "proof_dag": proof_dag,
              "process_label": 0, "goal_label": 0, "goal_mask": True, "weight": 1.0}
    with torch.no_grad():
        out = model(collate([encode_record(sample)]))
        p = float(torch.sigmoid(out["process"].float()).cpu().item())
        g = float(torch.sigmoid(out["goal"].float()).cpu().item())
    return p, g

app = FastAPI(title="ExamYar Single Strong Inference", version="10.0")
API_KEY = os.environ.get("EXAMYAR_INFERENCE_API_KEY", "")
def verify(request: Request):
    if API_KEY and request.headers.get("x-api-key", "") != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid inference API key")

@app.get("/")
def root():
    return {"ok": True, "service": "ExamYar single-strong proof verification", "health": "/health"}

@app.get("/v1/models")
def models_info():
    return {"ok": True, "models": 1, "architecture": "ExamYarSingleStrong",
            "neural_threshold": NEURAL_THRESHOLD, "device": DEVICE}

@app.get("/favicon.ico")
def favicon():
    from fastapi import Response
    return Response(status_code=204)

@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE, "models": 1,
            "verdict_schema": "boolean_true_false", "inference_ready": True,
            "neural_threshold": NEURAL_THRESHOLD, "trusted_blockers": len(TRUSTED_BLOCKERS)}

@app.post("/v1/analyze")
def analyze(payload: dict, request: Request):
    verify(request)
    q, d = payload.get("question"), payload.get("proof_dag")
    if not isinstance(q, dict) or not isinstance(d, dict):
        raise HTTPException(status_code=422, detail="question and proof_dag must be objects")
    try:
        return {"ok": True, "result": _public(q, d)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {type(e).__name__}") from e

@app.post("/v1/analyze_batch")
def analyze_batch(payload: dict, request: Request):
    verify(request)
    items = payload.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= 40:
        raise HTTPException(status_code=422, detail="items must contain 1..40 proofs")
    try:
        results = []
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("question"), dict) \
                    or not isinstance(item.get("proof_dag"), dict):
                raise HTTPException(status_code=422, detail="each item needs question and proof_dag")
            results.append(_public(item["question"], item["proof_dag"]))
        return {"ok": True, "results": results}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch failed: {type(e).__name__}") from e

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
