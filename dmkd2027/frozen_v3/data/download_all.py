"""Parallel downloader & official-taxonomy parser for DBpedia, NABirds, and DomainNet."""
import os, sys, json, csv, io, re, struct, zlib, tarfile, collections, subprocess, time
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ["DCH_WORK"] + "/frozen_v3/data"

def dl_file(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"SKIP exists: {dst} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return dst
    tmp = dst + ".part"
    t0 = time.time()
    cmd = ["curl", "-sSL", "--retry", "3", "-o", tmp, url]
    subprocess.check_call(cmd)
    os.replace(tmp, dst)
    print(f"DONE {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
    return dst

def prep_nabirds_meta():
    """Extract official Cornell hierarchy.txt, classes.txt, image_class_labels.txt, train_test_split.txt via ZIP64 range."""
    out_dir = f"{BASE}/nabirds"
    if os.path.exists(f"{out_dir}/hierarchy.txt"):
        return
    url = "https://huggingface.co/datasets/antokun/nabirds/resolve/main/nabirds.zip"
    out = subprocess.check_output(["curl", "-sI", "-L", "-m", "20", "-w", "\nFINAL_URL:%{url_effective}\n", url]).decode("utf-8", errors="ignore")
    final_url = [l.split("FINAL_URL:")[1].strip() for l in out.splitlines() if l.startswith("FINAL_URL:")][0]
    fsize = [int(l.split(":")[1].strip()) for l in out.splitlines() if l.lower().startswith("content-length:")][-1]
    def rget(a, b): return subprocess.check_output(["curl", "-s", "-m", "30", "-r", f"{a}-{b}", final_url])
    tail = rget(fsize - 65536, fsize - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    cd_sz, cd_off = struct.unpack("<II", tail[eocd+12:eocd+20])
    if cd_sz == 0xffffffff or cd_off == 0xffffffff:
        loc = tail.rfind(b"PK\x06\x07")
        z64_off = struct.unpack("<Q", tail[loc+8:loc+16])[0]
        z64 = rget(z64_off, z64_off + 100)
        cd_sz, cd_off = struct.unpack("<QQ", z64[40:56])
    cd = rget(cd_off, cd_off + cd_sz - 1)
    pos = 0; metas = {}
    want = {"hierarchy.txt", "classes.txt", "image_class_labels.txt", "train_test_split.txt"}
    while pos < len(cd):
        if cd[pos:pos+4] != b"PK\x01\x02": break
        cm, _, _, csz, usz, fl, el, cl = struct.unpack("<HIIIIHHH", cd[pos+10:pos+34])
        loff = struct.unpack("<I", cd[pos+42:pos+46])[0]
        fn = cd[pos+46:pos+46+fl].decode("utf-8", errors="ignore")
        ex = cd[pos+46+fl:pos+46+fl+el]
        if fn in want:
            ep = 0
            while ep < len(ex):
                hid, hsz = struct.unpack("<HH", ex[ep:ep+4])
                if hid == 1:
                    vals = list(struct.unpack("<" + "Q"*(hsz//8), ex[ep+4:ep+4+hsz]))
                    vi = 0
                    if usz == 0xffffffff: usz = vals[vi]; vi += 1
                    if csz == 0xffffffff: csz = vals[vi]; vi += 1
                    if loff == 0xffffffff: loff = vals[vi]; vi += 1
                    break
                ep += 4 + hsz
            metas[fn] = (cm, csz, usz, loff)
        pos += 46 + fl + el + cl
    for fn, (cm, csz, usz, loff) in metas.items():
        lh = rget(loff, loff + 256)
        lfl, lel = struct.unpack("<HH", lh[26:30])
        ds = loff + 30 + lfl + lel
        raw = rget(ds, ds + csz - 1)
        data = zlib.decompress(raw, -15) if cm == 8 else raw
        open(f"{out_dir}/{fn}", "wb").write(data)
    print(f"DONE nabirds official Cornell txt files: {sorted(metas.keys())}", flush=True)

def prep_domainnet_meta():
    out_dir = f"{BASE}/domainnet"
    if os.path.exists(f"{out_dir}/divisions_official.json"):
        return
    dl_file("https://arxiv.org/e-print/1812.01754", f"{out_dir}/peng2019_1812.01754.tar.gz")
    dl_file("https://huggingface.co/datasets/wltjr1007/DomainNet/raw/main/README.md", f"{out_dir}/hf_README.md")
    tf = tarfile.open(f"{out_dir}/peng2019_1812.01754.tar.gz")
    ztxt = tf.extractfile("Appendix/z_table_11_12_13.tex").read().decode("utf-8", errors="ignore")
    cur_div = None
    cls_to_divs = collections.defaultdict(list)
    for line in ztxt.splitlines():
        m = re.search(r"\\BV\{([^}]+)\}", line)
        if m and "multicolumn" in line:
            cur_div = m.group(1).strip()
            continue
        if cur_div is None or any(k in line for k in ("\\textbf", "\\hline", "\\cline", "tabular", "caption")):
            continue
        l = re.sub(r"\\\\.*$", "", line).strip()
        if "&" in l:
            parts = [p.strip() for p in l.split("&")]
            for i in range(0, len(parts), 8):
                if i + 7 < len(parts):
                    cls = parts[i].strip()
                    if cls and not cls.startswith("\\") and re.match(r"^[0-9]+$", parts[i+1]):
                        cls_to_divs[cls].append(cur_div)
    json.dump(dict(cls_to_divs), open(f"{out_dir}/divisions_official.json", "w"), indent=2)
    print(f"DONE domainnet official divisions ({len(cls_to_divs)} unique classes)", flush=True)

if __name__ == "__main__":
    t0 = time.time()
    jobs = [
        ("https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes/resolve/main/DBPEDIA_train.csv",
         f"{BASE}/dbpedia/DBPEDIA_train.csv"),
        ("https://huggingface.co/datasets/zguo0525/nabirds-dataset/raw/main/README.md",
         f"{BASE}/nabirds/hf_README.md"),
    ]
    for i in range(10):
        jobs.append((
            f"https://huggingface.co/datasets/zguo0525/nabirds-dataset/resolve/main/data/train-{i:05d}-of-00010.parquet",
            f"{BASE}/nabirds/pq/train-{i:05d}-of-00010.parquet",
        ))
    for i in range(3):
        jobs.append((
            f"https://huggingface.co/datasets/wltjr1007/DomainNet/resolve/main/data/train-{i:05d}-of-00003.parquet",
            f"{BASE}/domainnet/pq/train-{i:05d}-of-00003.parquet",
        ))
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(dl_file, u, d) for u, d in jobs]
        futs.append(ex.submit(prep_nabirds_meta))
        futs.append(ex.submit(prep_domainnet_meta))
        for f in futs:
            f.result()
    print(f"ALL_DOWNLOADS_COMPLETE in {time.time()-t0:.1f}s", flush=True)
