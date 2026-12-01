"""Minimal R .rds (XDR) reader for a data.frame of atomic columns. Works around pyreadr failing on Turkish strings > 2 KB."""
import gzip, struct, sys

class R:
    def __init__(self, f): self.f=f; self.refs=[]
    def i(self): return struct.unpack('>i', self.f.read(4))[0]
    def d(self, n): return struct.unpack('>%dd'%n, self.f.read(8*n))
    def item(self):
        fl=self.i(); t=fl&0xFF; attr=bool(fl&0x200); tag=bool(fl&0x400)
        if t==254 or t==242 or t==241 or t==253 or t==252 or t==251 or t==250: return None
        if t==255: 
            k=fl>>8
            if k==0: k=self.i()
            return self.refs[k-1]
        if t==1:
            s=self.item(); self.refs.append(s); return s
        if t==9:
            n=self.i()
            if n==-1: return None
            return self.f.read(n)
        if t==2:   # pairlist
            out=[]
            while True:
                a=self.item() if attr else None
                tg=self.item() if tag else None
                car=self.item(); out.append((tg,car))
                fl=self.i(); t2=fl&0xFF
                if t2==254: break
                if t2!=2: raise ValueError('pairlist cdr type %d'%t2)
                attr=bool(fl&0x200); tag=bool(fl&0x400)
            return out
        if t==238:  # ALTREP
            info=self.item(); state=self.item(); a=self.item(); return ('ALT',info,state)
        if t in (13,10):
            n=self.i(); v=struct.unpack('>%di'%n, self.f.read(4*n))
        elif t==14:
            n=self.i(); v=self.d(n)
        elif t==16:
            n=self.i(); v=[self.item() for _ in range(n)]
        elif t==19:
            n=self.i(); v=[self.item() for _ in range(n)]
        else: raise ValueError('unsupported SEXP type %d'%t)
        a=self.item_attr() if attr else None
        return (v,a) if t in (13,10,14,16,19) and False else (Vec(t,v,a))
    def item_attr(self):
        fl=self.i(); t=fl&0xFF
        assert t==2, t
        out=[]
        attr=bool(fl&0x200); tag=bool(fl&0x400)
        while True:
            if attr: self.item()
            tg=self.item() if tag else None
            car=self.item(); out.append((tg,car))
            fl=self.i(); t2=fl&0xFF
            if t2==254: break
            attr=bool(fl&0x200); tag=bool(fl&0x400)
        return out

class Vec:
    def __init__(s,t,v,a): s.t=t; s.v=v; s.a=a

def read_df(path):
    f=gzip.open(path,'rb',9)  # streaming
    assert f.read(2)==b'X\n'
    r=R(f); ver=r.i(); r.i(); r.i()
    if ver==3: n=r.i(); f.read(n)
    df=r.item()
    names=None
    for tg,car in df.a:
        if tg==b'names': names=[x.decode() for x in car.v]
    cols={}
    for nm,c in zip(names,df.v):
        cols[nm]=c.v
    return cols


def read_rds_df(path, builtin_first=False, usecols=None):
    """Read an .rds data.frame into pandas.  pyreadr first (builtin_first=True: Turkey, whose long strings pyreadr cannot read and
    whose failed attempt can run a small machine out of memory); if it fails (it cannot read some long Turkish strings) use the
    built-in reader above.  Strings come back as str (NA -> None), integers keep NA as None, doubles as float."""
    import pandas as pd
    if not builtin_first:
        try:
            import pyreadr
            return pyreadr.read_r(str(path))[None]
        except Exception as e:                               # noqa: BLE001
            print(f"[rds] pyreadr failed ({type(e).__name__}); using the built-in reader")
    cols = read_df(str(path))
    out = {}
    for name, v in cols.items():
        if usecols is not None and name not in usecols:
            continue                                         # keeps a 800K-row, 39-column file inside a small machine's memory
        v = list(v)
        if v and isinstance(next((x for x in v if x is not None), None), (bytes, bytearray)):
            v = [x.decode("utf-8", "replace") if x is not None else None for x in v]
        elif v and all(isinstance(x, int) for x in v):
            v = [None if x == -2147483648 else x for x in v]
        out[name] = v
    return pd.DataFrame(out)
