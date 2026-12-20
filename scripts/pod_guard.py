"""Local watchdog. Never store credentials in the workspace."""
import json
import subprocess
from pathlib import Path

def api(path,method="GET",payload=None):
    key=(Path.home()/".config/runpod/api_key").read_text().strip()
    if not key or any(c in key for c in '\r\n"\\'):
        raise ValueError("invalid key file")
    res=subprocess.run(["curl","-q","-fsS",*(["-H","Content-Type: application/json","--data",json.dumps(payload)] if payload else []),"--max-time","20","--request",method,"--config","-","https://api.runpod.io/v2/"+path],input='header = "Authorization: Bearer '+key+'"\n',capture_output=True,text=True)
    if res.returncode:
        raise RuntimeError("curl status "+str(res.returncode))
    return json.loads(res.stdout or "null")

import argparse
from datetime import datetime, timezone, timedelta
import os


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))


def identify():
    pod_id=os.environ["RESEARCH_POD"]
    volume=os.environ["RESEARCH_VOLUME"]
    if not pod_id.isalnum():
        raise ValueError("invalid pod")
    data=api("pods/"+pod_id)
    pod=data.get("pod", data)
    direct=pod["ssh"]["direct"]
    if (direct["host"] == os.environ["RESEARCH_IP"] and direct["port"] == int(os.environ["RESEARCH_PORT"])
        and pod["status"]=="RUNNING" and pod["id"]==pod_id
        and pod["mounts"]["network"]==[{"path":"/workspace","volumeId":volume}]):
        return pod
    raise RuntimeError("Pod identity mismatch")
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--schedule", action="store_true")
    args=parser.parse_args()
    d=identify()
    rate=float(d["cost"])
    now=datetime.now(timezone.utc)
    start=timestamp(d["startedAt"])
    limit=start+timedelta(hours=39/max(rate,.9))
    if d.get("stopAt"):
        limit=min(limit,timestamp(d["stopAt"]))
    if d["locked"] or limit <= now+timedelta(minutes=5):
        raise RuntimeError("Check lock or deadline")
    hours=(now-start).total_seconds()/3600
    print("GPU hours and estimated USD",round(hours,3),round(hours*rate,3))
    if args.schedule and not (d["stopAt"] and timestamp(d["stopAt"])<=limit):
        api("pods/"+d["id"],"PATCH",{"stopAt":limit.isoformat(timespec="seconds").replace("+00:00","Z")})
    print("Scheduled stop", identify()["stopAt"])

if __name__=="__main__":
    main()
