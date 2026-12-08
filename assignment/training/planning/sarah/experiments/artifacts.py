"""Portable data-only bundles; no model loading or extraction of executable files."""
import argparse,hashlib,json,os,stat,zipfile
from pathlib import Path,PurePosixPath
FOLDERS=("pilot","pretrained-smoke","extended_pilot","state_timing","trajectory_scoring","failure_timeline","paired_continuation")
SUFFIXES={".json",".csv",".npz",".png",".md"}
def digest(data):return hashlib.sha256(data).hexdigest()
def safe_name(name):
    p=PurePosixPath(name)
    if "\\" in name or ":" in name or p.is_absolute() or ".." in p.parts or str(p)!=name:
        raise ValueError("Unsafe archive path: "+name)
    if len(p.parts)<2 or p.parts[0] not in FOLDERS or p.suffix not in SUFFIXES:
        raise ValueError("Unexpected artifact: "+name)
    return p
def export_bundle(root,archive):
    root=root.resolve();archive=archive.resolve()
    if archive.exists():raise ValueError("Refusing to overwrite archive")
    entries={};files=[]
    for folder in FOLDERS:
        for path in sorted((root/folder).rglob("*")):
            if path.is_symlink():raise ValueError("Symlink in artifact tree")
            if path.is_file() and path.suffix in SUFFIXES:
                name=path.relative_to(root).as_posix();safe_name(name)
                data=path.read_bytes();entries[name]=dict(size=len(data),sha256=digest(data));files.append((path,name))
    if not files:raise ValueError("No artifacts found")
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED) as z:
        for path,name in files:z.write(path,name)
        z.writestr("BUNDLE.json",json.dumps(dict(schema="diagnostic-bundle-v1",files=entries),indent=2))
    checksum=digest(archive.read_bytes())
    archive.with_suffix(archive.suffix+".sha256").write_text(checksum+"  "+archive.name+"\n")
    print(json.dumps(dict(archive=str(archive),sha256=checksum,files=len(files),bytes=archive.stat().st_size)))
def verify_bundle(archive,expected):
    if digest(archive.read_bytes())!=expected:raise ValueError("Archive checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or "BUNDLE.json" not in names:raise ValueError("Invalid archive inventory")
        if sum(i.file_size for i in z.infolist())>512*1024*1024:raise ValueError("Bundle exceeds 512 MiB limit")
        manifest=json.loads(z.read("BUNDLE.json"))
        if manifest["schema"]!="diagnostic-bundle-v1":raise ValueError("Unknown schema")
        if set(names)!=(set(manifest["files"])|{"BUNDLE.json"}):raise ValueError("Inventory mismatch")
        for name,entry in manifest["files"].items():
            safe_name(name);info=z.getinfo(name)
            if stat.S_ISLNK(info.external_attr>>16):raise ValueError("Symlink member")
            data=z.read(name)
            if len(data)!=entry["size"] or digest(data)!=entry["sha256"]:raise ValueError("Corrupt member: "+name)
    return manifest
def install(archive,dest,expected):
    manifest=verify_bundle(archive,expected)
    if dest.exists():raise ValueError("Destination exists; choose a new directory")
    if any(p.is_symlink() for p in [dest.parent,*dest.parents]):raise ValueError("Symlink destination ancestor")
    dest.mkdir(parents=True)
    # Never use extractall; every member was validated before any destination write.
    with zipfile.ZipFile(archive) as z:
        for name in manifest["files"]:
            target=dest.joinpath(*safe_name(name).parts);target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as f:f.write(z.read(name))
        (dest/"BUNDLE.json").write_text(json.dumps(manifest,indent=2))
    print("Verified and installed",len(manifest["files"]),"files in",dest)
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    ex=sub.add_parser("export");ex.add_argument("--results-root",type=Path,required=True);ex.add_argument("--archive",type=Path,required=True)
    for command in ["verify","import"]:
        q=sub.add_parser(command);q.add_argument("--archive",type=Path,required=True);q.add_argument("--sha256",required=True)
        if command=="import":q.add_argument("--dest",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="export":export_bundle(a.results_root,a.archive)
    elif a.mode=="verify":print("Verified",len(verify_bundle(a.archive,a.sha256)["files"]),"files")
    else:install(a.archive,a.dest,a.sha256)
if __name__=="__main__":main()
