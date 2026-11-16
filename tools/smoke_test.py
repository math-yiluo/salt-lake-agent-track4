"""Check every public unit offline. No model credentials or calls are used."""
from __future__ import annotations
import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def require(condition, message):
    if not condition:
        raise ValueError(message)

def check(unit, answer_file, schema=None):
    raw = answer_file.read_bytes()
    require(not raw.startswith(b"\xef\xbb\xbf"),"UTF-8 BOM")
    def invalid(value):
        raise ValueError("Non-finite JSON constant: " + value)
    answer = json.loads(raw.decode("utf-8"),parse_constant=invalid)
    if schema is not None:
        import jsonschema
        jsonschema.validate(answer,schema)
    task = json.loads((unit/"task.json").read_text(encoding="utf-8"))
    manifest = json.loads((unit/"manifest.json").read_text(encoding="utf-8"))
    require(answer["task_id"] == task["task_id"],"Wrong task_id")
    rows = answer["entity_predictions"]
    roster = [r["entity_id"] for r in task["entities"]]
    actual = [r["entity_id"] for r in rows]
    require(len(set(actual)) == len(actual) and set(actual) == set(roster),"Roster mismatch")
    table = "\n".join(json.dumps(r,ensure_ascii=False,separators=(", ",": ")) for r in task["entities"])
    ranges,offset = {},0
    for row in task["entities"]:
        line = json.dumps(row,ensure_ascii=False,separators=(", ",": "))
        ranges[row["entity_id"]] = (offset,offset+len(line))
        offset += len(line)+1
    documents = {}
    for entry in manifest["files"]:
        rel = entry.get("path","")
        if entry.get("role") == "corpus" and rel.startswith("corpus/") and rel.endswith(".json"):
            documents[Path(rel).stem] = (entry,json.loads((unit/rel).read_text(encoding="utf-8")))
    def number(v):
        return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
    cutoff = datetime.date.fromisoformat(task["cutoff_date"])
    for row in rows:
        eid,iv = row["entity_id"],row["interval"]
        require(iv["level"] == task.get("interval_level",0.9),"Wrong interval level")
        require(number(iv["lo"]) and number(iv["hi"]) and iv["lo"] <= iv["hi"],"Invalid interval")
        if task["target"]["type"] == "classification":
            require(row.get("label") in task["target"]["labels"],"Invalid label")
        else:
            require(number(row.get("point_forecast")),"Missing numeric forecast")
        if "point_forecast" in row:
            require(number(row["point_forecast"]) and iv["lo"] <= row["point_forecast"] <= iv["hi"],
                    "Forecast outside interval")
        require(bool(row.get("claims")),"Missing claims")
        for claim in row["claims"]:
            start,end = claim["span_start"],claim["span_end"]
            require(type(start) is int and type(end) is int and 0 <= start < end,"Invalid offsets")
            if claim["doc_id"] == "task":
                text = table
                low,high = ranges[eid]
                require(low <= start < end <= high,"Task citation outside entity row")
            else:
                entry,document = documents[claim["doc_id"]]
                text = document["text"]
                require(entry.get("shared") is True or eid in entry.get("entity_ids",[]),"Unbound citation")
                require(datetime.date.fromisoformat(document["doc_date"]) <= cutoff,"Post-cutoff citation")
            require(end <= len(text) and text[start:end] == claim["claim"] and claim["claim"].strip(),
                    "Citation not an exact nonempty span")
    return answer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units",required=True,type=Path)
    parser.add_argument("--image",help="Run in Docker; otherwise use this Python interpreter")
    parser.add_argument("--schema",type=Path,help="Optional official analysis.schema.json")
    args = parser.parse_args()
    units = sorted(p for p in args.units.resolve().iterdir() if (p/"task.json").is_file())
    require(bool(units),"No units found")
    schema = json.loads(args.schema.read_text(encoding="utf-8")) if args.schema else None
    env = {k:v for k,v in os.environ.items() if not k.startswith(("MODEL_","T4_","QFBENCH_"))
           and k.lower() not in ("http_proxy","https_proxy","all_proxy","no_proxy")}
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT),PYTHONIOENCODING="utf-8")
    with tempfile.TemporaryDirectory(prefix="salt-lake-smoke-") as temp:
        for unit in units:
            output = Path(temp)/unit.name
            output.mkdir(mode=0o777)
            output.chmod(0o777)
            if args.image:
                cmd = ["docker","run","--rm","--platform","linux/amd64","--network","none",
                    "--read-only","--user","65534:65534","--pids-limit","256",
                    "--ulimit","nofile=1024:1024","--tmpfs","/tmp:size=64m,noexec,nosuid,nodev",
                    "--mount",f"type=bind,src={unit},dst=/input,readonly",
                    "--mount",f"type=bind,src={output},dst=/output",args.image,"analyze",
                    "--task","/input/task.json","--corpus","/input/corpus","--out","/output/answer.json"]
            else:
                cmd = [sys.executable,"-B","-m","t4agent","analyze","--task",str(unit/"task.json"),
                       "--corpus",str(unit/"corpus"),"--out",str(output/"answer.json")]
            result = subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,
                encoding="utf-8",errors="replace",timeout=600)
            require(result.returncode == 0,f"{unit.name} exit {result.returncode}: {result.stderr[-2000:]}")
            require((output/"answer.json").is_file(),f"{unit.name}: missing answer")
            answer = check(unit,output/"answer.json",schema)
            print(f"PASS {unit.name}: {len(answer['entity_predictions'])} entities")
    suffix = " + official JSON Schema" if schema else ""
    print(f"PASS {len(units)} offline units: roster, intervals, exact citations{suffix}")
    print("Offline fallback only; no model-quality or Final-score claim.")

if __name__ == "__main__":
    main()
