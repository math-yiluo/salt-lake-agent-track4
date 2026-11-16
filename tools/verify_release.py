"""Verify Final source locally, in a Docker image, or anonymously on Docker Hub."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "release/image.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((ROOT / "release/source-sha256.json").read_text(encoding="utf-8"))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def compare(actual, label):
    missing = sorted(set(EXPECTED) - set(actual))
    extra = sorted(set(actual) - set(EXPECTED))
    changed = sorted(k for k in set(EXPECTED) & set(actual) if EXPECTED[k] != actual[k])
    require(not (missing or extra or changed),
            f"{label}: missing={missing}, extra={extra}, changed={changed}")
    print(f"PASS {label}: {len(EXPECTED)} runtime files match")

def registry():
    repo = "lawngaingai/t4-agent"
    url = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:" + repo + ":pull"
    with urllib.request.urlopen(url, timeout=60) as response:
        token = json.load(response)["token"]
    accept = ", ".join(["application/vnd.oci.image.index.v1+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json"])
    def get(kind, digest):
        request = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/{kind}/{digest}",
            headers={"Authorization": "Bearer " + token, "Accept": accept})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        require("sha256:" + sha(data) == digest, "Registry hash mismatch: " + digest)
        return data
    index = json.loads(get("manifests", META["index_digest"]))
    matches = [m for m in index["manifests"] if m.get("platform", {}).get("os") == "linux"
               and m.get("platform", {}).get("architecture") == "amd64"]
    require(len(matches) == 1, "Expected one linux/amd64 manifest")
    require(matches[0]["digest"] == META["platform_manifest_digest"], "Platform changed")
    manifest = json.loads(get("manifests", matches[0]["digest"]))
    require(manifest["config"]["digest"] == META["config_digest"], "Config changed")
    config = json.loads(get("blobs", manifest["config"]["digest"]))
    require(config["architecture"] == "amd64" and config["os"] == "linux", "Wrong platform")
    actual = {}
    for layer in manifest["layers"]:
        data = get("blobs", layer["digest"])
        require(len(data) == layer["size"], "Layer size mismatch")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            for member in archive:
                name = member.name.removeprefix("./").lstrip("/")
                if name.startswith("app/") and "/.wh." in name:
                    raise ValueError("Unexpected application-tree whiteout")
                if name.startswith("app/t4agent/") and name.endswith(".py"):
                    require(member.isfile(), "Non-file source")
                    actual[name.removeprefix("app/")] = sha(archive.extractfile(member).read())
        print("PASS layer " + layer["digest"])
    compare(actual, "anonymous registry image")
    print("PASS all runnable blobs anonymously retrievable by digest")

def container(image):
    program = ("import hashlib,json,pathlib;p=pathlib.Path('/app');"
               "print(json.dumps({str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() "
               "for f in (p/'t4agent').rglob('*.py')}))")
    result = subprocess.run(["docker","run","--rm","--platform","linux/amd64","--network","none",
        "--read-only","--user","65534:65534",image,"python","-B","-c",program],
        capture_output=True,text=True,check=True,timeout=180)
    compare(json.loads(result.stdout), "container " + image)

def submission(filename):
    p = Path(filename)
    require(sha(p.read_bytes()) == META["submission_zip_sha256"], "ZIP hash differs")
    with zipfile.ZipFile(p) as archive:
        data = archive.read("submission.json")
    require(sha(data) == META["submission_json_sha256"], "Descriptor bytes differ")
    d = json.loads(data)
    require(d["image"] == {"registry":"docker.io","repository":"lawngaingai/t4-agent",
                          "digest":META["index_digest"]}, "Wrong image")
    require(d["license"] == META["license"] and d["models"] == META["models"],
            "License or model disclosure differs")
    print("PASS original submission ZIP and image reference; authentication proof not read")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image")
    parser.add_argument("--registry",action="store_true")
    parser.add_argument("--submission-zip")
    args = parser.parse_args()
    compare({str(p.relative_to(ROOT)).replace("\\","/"):sha(p.read_bytes())
             for p in (ROOT/"t4agent").rglob("*.py")},"local source")
    if args.submission_zip:
        submission(args.submission_zip)
    if args.registry:
        registry()
    if args.image:
        container(args.image)

if __name__ == "__main__":
    main()
