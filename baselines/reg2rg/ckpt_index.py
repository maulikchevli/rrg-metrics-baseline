"""List the tensors (key, dtype, shape) inside a torch.save() zip checkpoint WITHOUT loading it.

Works on a local file or on a Hugging Face file via HTTP range requests (only the zip central
directory and data.pkl are fetched, a few MB). Used to check that Trusure/Reg2RG pytorch_model.bin
covers every key of the official model's state_dict (it is loaded with strict=True).

  python ckpt_index.py hf://Trusure/Reg2RG/pytorch_model.bin [--json out.json]
  python ckpt_index.py /path/to/pytorch_model.bin
"""
from __future__ import annotations

import io, json, pickle, sys, zipfile


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, session, block=1 << 20):
        self.s, self.block, self.pos, self.cache = session, block, 0, {}
        r = session.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url = r.url                                         # resolved CDN URL
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.fetched = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _blk(self, i):
        if i not in self.cache:
            a, b = i * self.block, min(self.size, (i + 1) * self.block) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            r.raise_for_status()
            self.cache[i] = r.content
            self.fetched += len(r.content)
        return self.cache[i]

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out, p = bytearray(), self.pos
        while len(out) < n:
            i = p // self.block
            chunk = self._blk(i)[p - i * self.block:]
            take = chunk[: n - len(out)]
            out += take
            p += len(take)
        buf[:n] = out
        self.pos += n
        return n


class _Stub:
    def __init__(self, *a, **k): self.a = a


def tensor_index(fileobj):
    zf = zipfile.ZipFile(fileobj)
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
    data = zf.read(pkl)
    storages = {}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                def rebuild(storage, offset, size, stride, *rest):
                    return {"dtype": storage[0], "shape": list(size), "storage": storage[1], "offset": offset}
                return rebuild
            if mod == "torch._utils" and name == "_rebuild_parameter":
                return lambda t, *a: t
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if mod == "torch" and name.endswith("Storage"):
                return name
            if mod == "torch" and name in ("float16", "bfloat16", "float32", "int64"):
                return name
            return _Stub

        def persistent_load(self, pid):
            # ('storage', storage_type, key, location, numel)
            st = pid[1]
            dt = st if isinstance(st, str) else getattr(st, "a", st)
            storages[pid[2]] = pid[4]
            return (str(dt), pid[2], pid[4])

    obj = U(io.BytesIO(data)).load()
    return obj, zf


def main():
    src = sys.argv[1]
    if src.startswith("hf://"):
        import requests
        from huggingface_hub import get_token
        repo_file = src[5:]
        parts = repo_file.split("/")
        repo, fname = "/".join(parts[:2]), "/".join(parts[2:])
        s = requests.Session()
        tok = get_token()
        if tok:
            s.headers["Authorization"] = f"Bearer {tok}"
        f = HTTPRangeFile(f"https://huggingface.co/{repo}/resolve/main/{fname}", s)
        size = f.size
        fobj = io.BufferedReader(f, buffer_size=1 << 16)
    else:
        f = None
        fobj = open(src, "rb")
        import os
        size = os.path.getsize(src)
    obj, zf = tensor_index(fobj)
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    rows = []

    def walk(prefix, d):
        for k, v in d.items():
            if isinstance(v, dict) and "dtype" in v and "shape" in v:
                rows.append((prefix + k, v["dtype"], v["shape"]))
            elif isinstance(v, dict):
                walk(prefix + k + ".", v)
    walk("", sd)
    import collections
    print(f"file size {size}; tensors {len(rows)}; zip entries {len(zf.namelist())}"
          + (f"; fetched {f.fetched/2**20:.1f} MB" if f else ""))
    print("dtypes:", dict(collections.Counter(r[1] for r in rows)))
    if "--json" in sys.argv:
        json.dump(rows, open(sys.argv[sys.argv.index("--json") + 1], "w"))
    for r in rows[:5] + [("...", "", "")] + rows[-5:]:
        print("  ", r)


if __name__ == "__main__":
    main()
