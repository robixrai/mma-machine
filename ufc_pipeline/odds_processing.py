# Run once before the Elo/market cell, then again when a source changes.
# Only data/processed/ufc_odds.csv is updated. Originals are backed up on change.
import pandas as pd
import numpy as np
from pathlib import Path

def fill_ufc_odds():
    import os, re, shutil, tempfile, unicodedata
    from datetime import datetime
    root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p/"data/processed/ufc_prefight.csv").exists()), None)
    if root is None:
        raise FileNotFoundError("Run from mma-machine or its notebooks folder.")
    proc, raw = root/"data/processed", root/"data/raw"
    src, dest = raw/"ufcdata", proc/"ufc_odds.csv"
    def norm(s):
        if pd.isna(s): return ""
        return "".join(c for c in unicodedata.normalize("NFKD",str(s).casefold()) if c.isalnum())
    def read(path, usecols=None):
        return pd.read_csv(path, encoding="utf-8-sig", dtype="string", usecols=usecols)
    def keyed(d):
        ids = d.bout_id.str.strip().str.lower()
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError("Missing/duplicate bout_id. No file changed.")
        return d.assign(bout_id=ids).set_index("bout_id")
    def pick(d,*names):
        fields = {norm(c):c for c in d.columns}
        return next((fields[norm(c)] for c in names if norm(c) in fields),None)
    def number(v):
        return pd.to_numeric(v.astype("string").str.strip().str.replace("−","-",regex=False)
                             .str.replace(",","",regex=False).str.rstrip("%"),errors="coerce").astype(float)
    def prob(v):
        n = number(v)
        pct = v.astype("string").str.endswith("%").fillna(False)
        if n.gt(1).sum() > n.notna().sum()/2: pct = n.notna()
        n = n.where(~pct,n/100)
        return n.where(n.between(0,1,inclusive="neither"))
    def from_price(v):
        x = number(v)
        p = pd.Series(np.where(x<0,-x,100)/(100+x.abs()),index=v.index)
        return p.where(x.abs().ge(100)&np.isfinite(x))
    def pair(a,b):
        return (a/(a+b)).where(a.gt(0)&b.gt(0))
    def code(v):
        return v.astype("string").str.lower().str.extract(r'(?<![0-9a-f])([0-9a-f]{16})(?![0-9a-f])',expand=False)
    def unique_map(keys,values):
        k = pd.Series(list(keys),dtype=object)
        return {a:b for a,b,ok in zip(k,values,~k.duplicated(False)) if ok and pd.notna(a)}
    def names_key(dt,x,y):
        return [(day,*sorted((u,v))) if pd.notna(day) and u and v and u!=v else None
                for day,u,v in zip(dt,x,y)]
    def date(v):
        return pd.to_datetime(v,format="mixed",errors="coerce").dt.normalize()
    pre = keyed(read(proc/"ufc_prefight.csv",["bout_id","date","A","B","A_id","B_id"]))
    idx = pre.index
    days = date(pre.date)
    if days.isna().any(): raise ValueError("Invalid pre-fight dates")
    A,B = pre.A.map(norm),pre.B.map(norm)
    key = names_key(days,A,B)
    by_names = unique_map(key,idx)
    labels = keyed(read(proc/"ufc_labels.csv",lambda c:c in {"bout_id","legacy_fight_id","A_is_legacy_red"})).reindex(idx)
    old = keyed(read(dest)) if dest.exists() else pd.DataFrame(index=idx)
    if len(old.index.difference(idx)):
        raise ValueError("Existing odds include unknown bout IDs. Resolve before overwriting.")
    out = old.reindex(idx).copy()
    required = ["A_odds","B_odds","A_open_prob","B_open_prob","A_close_prob","B_close_prob",
                "open_source","close_source","price_kind"]
    for col in required:
        if col not in out: out[col] = pd.NA
    for col in required[:6]:
        vals = prob(out[col]) if col.endswith("prob") else number(out[col])
        if (out[col].notna() & vals.isna()).any(): raise ValueError(f"Invalid existing {col}. Original untouched.")
        out[col] = vals
    for col in required[6:]: out[col]=out[col].astype("string")
    for phase in ("open","close"):
        x,y = (f"{s}_{phase}_prob" for s in "AB")
        if ((out[x]+out[y]-1).abs()>0.001).any(): raise ValueError(f"Inconsistent existing {phase} probabilities.")
        out[x] = out[x].fillna(1-out[y])
        out[y] = out[y].fillna(1-out[x])
        out.loc[out[x].notna() & out[phase+"_source"].isna(),phase+"_source"]="existing"
    def use_prices(aa,bb,origin):
        p = pair(from_price(aa),from_price(bb))
        take = out.A_close_prob.isna() & p.notna()
        if origin!="existing":
            take &= out.A_odds.isna() & out.B_odds.isna()
        out.loc[take,"A_odds"],out.loc[take,"B_odds"] = aa[take],bb[take]
        out.loc[take,"A_close_prob"],out.loc[take,"B_close_prob"] = p[take],1-p[take]
        out.loc[take,"close_source"] = origin
        out.loc[take,"price_kind"] = "existing_assumed_close"
    use_prices(out.A_odds.copy(),out.B_odds.copy(),"existing")


    # Restore older paired prices first. No winner or finish data is used for matching.
    for path in [proc/"ufc_clean.csv",raw/"ufc-master.csv"]:
        if not path.exists(): continue
        d=read(path,lambda c:c in {"date","R_fighter","B_fighter","R_odds","B_odds","fight_id"})
        if not {"date","R_fighter","B_fighter","R_odds","B_odds"}<=set(d): continue
        dates = date(d.date)
        red,blue = d.R_fighter.map(norm),d.B_fighter.map(norm)
        redprice,blueprice = number(d.R_odds),number(d.B_odds)
        prices = pd.DataFrame(index=idx,columns=["a","b"],dtype=float)
        def put(bid,j,r):
            prices.loc[bid] = (redprice[j],blueprice[j]) if r else (blueprice[j],redprice[j])
        for k,j in unique_map(names_key(dates,red,blue),d.index).items():
            if k in by_names:
                bid = by_names[k]
                put(bid,j,red[j]==A[bid])
        if path.name=="ufc_clean.csv" and "fight_id" in d and {"legacy_fight_id","A_is_legacy_red"}<=set(labels):
            legacy = unique_map(number(d.fight_id),d.index)
            for bid,val,flag in zip(idx,number(labels.legacy_fight_id),labels.A_is_legacy_red):
                j=legacy.get(val)
                flag=str(flag).lower()
                if j is None or dates[j]!=days[bid] or flag not in ("true","false","1","0"): continue
                r=flag in ("true","1")
                u,v=(red[j],blue[j]) if r else (blue[j],red[j])
                if (u==A[bid] or v==B[bid]) and u!=B[bid] and v!=A[bid]: put(bid,j,r)
        use_prices(prices.a,prices.b,path.name)
    baseline = out.A_close_prob.notna().copy()

    # The wide file may list the winner first. Match fighters explicitly by identity.
    w = read(src/"ufc_all_fights_wide.csv")
    cw = read(src/"id_crosswalk_all.csv")
    def id_field(d):
        options = [c for c in d if re.search("fight|bout|ufcstats",norm(c)) and
                   re.search("id|url|link|key|^ufcstats$",norm(c))]
        scores = [(code(d[c]).isin(idx).sum(),c) for c in options]
        hits,col = max(scores,default=(0,None))
        return col if hits else None
    direct,via = id_field(w),id_field(cw)
    ids = code(w[direct]) if direct else pd.Series(pd.NA,index=w.index,dtype="string")
    if via:
        for join in ["fight_id","bout_id","fight_key","fight_uid","id"]:
            a,b=pick(w,join),pick(cw,join)
            if not a or not b: continue
            linked = w[a].map(unique_map(cw[b],code(cw[via])))
            if (ids.notna() & linked.notna() & ids.ne(linked)).any():
                raise ValueError("Wide and crosswalk fight IDs disagree.")
            ids = ids.fillna(linked)
            if linked.notna().any(): break
    dt = pick(w,"event_date","fight_date","date","bout_date","event_day")
    D = date(w[dt]) if dt else pd.Series(pd.NaT,index=w.index)
    def field(i,*stems):
        return pick(w,*[s for stem in stems for s in
            [f"f{i}_{stem}",f"fighter{i}_{stem}",f"{stem}_f{i}",f"{stem}_{i}",f"p{i}_{stem}"]])
    def guess(i,known,as_id):
        # Fallback for renamed columns. Accept only side-specific identity fields.
        hits = []
        for c in w:
            if not re.match(rf"^(?:f|fighter|p){i}(?![0-9])",norm(c)): continue
            if not re.search("name|fighter|url|id|ufcstats",norm(c)): continue
            vals = code(w[c]) if as_id else w[c].map(norm)
            hits.append((int(vals.isin(known).sum()),c))
        count,c = max(hits,default=(0,None))
        return c if count else None
    def person(i):
        col = field(i,"name","fighter_name","full_name","fighter","name_ufcstats") or pick(w,f"fighter{i}",f"f{i}")
        idcol = field(i,"ufcstats_id","ufcstats_fighter_id","fighter_id","id","ufcstats_url","url")
        known_names = set(A)|set(B)
        known_ids = set(pre.A_id)|set(pre.B_id)
        if not col or not w[col].map(norm).isin(known_names).any(): col=guess(i,known_names,False)
        if not idcol or not code(w[idcol]).isin(known_ids).any(): idcol=guess(i,known_ids,True)
        print("Side",i,"name:",col,"ID:",idcol)
        empty = pd.Series("",index=w.index)
        return (w[col].map(norm) if col else empty,code(w[idcol]).fillna("") if idcol else empty)
    n1,i1=person(1)
    n2,i2=person(2)
    print("Wide table:",len(w),"rows | date:",dt,"| direct ID:",direct,"| crosswalk ID:",via)
    def line(phase):
        roots = ["open","opening"] if phase=="open" else ["close","closing","close_mid","closing_mid"]
        variants = [r+"_"+suffix for r in roots for suffix in
                    ("prob_novig","novig_prob","prob_no_vig","prob_fair","mid_novig_prob","prob_novig_midpoint","midpoint_prob_novig","prob_novig_mid","mid_prob_novig","prob")]
        for kind,stems,converter in [
            ("probability",variants,prob),
            ("moneyline",[r+"_"+s for r in roots for s in ("odds","ml","moneyline","american","odds_american","line")]+roots,from_price)]:
            for stem in stems:
                c1,c2=field(1,stem),field(2,stem)
                if c1 and c2:
                    v=pair(converter(w[c1]),converter(w[c2]))
                    if v.notna().any():
                        print(phase,c1,c2,"| usable pairs",v.notna().sum())
                        return v
                if kind=="probability" and "novig" in norm(stem) and bool(c1)!=bool(c2):
                    v=prob(w[c1 or c2])
                    if v.notna().any():
                        print(phase,c1 or c2,"| complementary no-vig probabilities")
                        return v if c1 else 1-v
        candidates=[c for c in w if re.search("open|clos|prob|odds|moneyline",c,re.I)]
        raise ValueError(f"Missing usable {phase} fields. No output written. Columns: {candidates}")
    opening,closing = line("open"),line("close")
    # Require one unambiguous match, irrespective of source row order.
    links,review = {},[]
    widekeys=names_key(D,n1,n2)
    unique_keys=unique_map(widekeys,w.index)
    for j,k in enumerate(widekeys):
        rawid=ids[j] if pd.notna(ids[j]) else None
        byname=by_names.get(k) if k in unique_keys else None
        bid=rawid or byname
        if bid not in pre.index: continue
        if (byname and byname!=bid) or (pd.notna(D[j]) and abs((D[j]-days[bid]).days)>1):
            review.append((bid,j,"date or ID conflict")); continue
        u,v=str(pre.at[bid,"A_id"]).lower(),str(pre.at[bid,"B_id"]).lower()
        fwd=bool((i1[j] and i1[j]==u) or (i2[j] and i2[j]==v) or (n1[j] and n1[j]==A[bid]) or (n2[j] and n2[j]==B[bid]))
        rev=bool((i1[j] and i1[j]==v) or (i2[j] and i2[j]==u) or (n1[j] and n1[j]==B[bid]) or (n2[j] and n2[j]==A[bid]))
        if (i1[j] and i1[j]==i2[j]) or (n1[j] and n1[j]==n2[j]) or fwd==rev or (i1[j] and i1[j] not in (u,v)) or (i2[j] and i2[j] not in (u,v)):
            review.append((bid,j,"check fighter IDs or names")); continue
        if bid in links: review.append((bid,j,"duplicate source")); links[bid]=None
        else: links[bid]=(j,fwd)
    matched = {k:v for k,v in links.items() if v is not None}
    if not matched:
        raise ValueError(f"No verified matches. No file written. Wide names: {list(w)[:45]} | crosswalk: {list(cw)[:30]}")
    rows=list(matched)
    indices,forward=zip(*matched.values())
    for phase,values in [("open",opening),("close",closing)]:
        first=values.iloc[list(indices)].to_numpy()
        p=pd.Series(np.where(forward,first,1-first),index=rows).reindex(idx)
        x,z="A_"+phase+"_prob","B_"+phase+"_prob"
        take=out[x].isna() & p.notna()
        out.loc[take,x],out.loc[take,z]=p[take],1-p[take]
        out.loc[take,phase+"_source"]="ufcdata"
    # Compatibility with existing cell 5: fair American equivalents for probability-only rows.
    # These are model inputs, NOT observed bookmaker quotes. Never mix or overwrite one side.
    def fair(p):
        return np.where(p>=.5,-100*p/(1-p),100*(1-p)/p)
    fill=out.A_odds.isna() & out.B_odds.isna() & out.A_close_prob.notna()
    for s in "AB": out.loc[fill,s+"_odds"]=fair(out.loc[fill,s+"_close_prob"])
    out.loc[fill,"price_kind"]="fair_equivalent_only"
    for phase in ["open","close"]:
        p,q=out["A_"+phase+"_prob"],out["B_"+phase+"_prob"]
        if not p.isna().equals(q.isna()) or ((p+q-1).abs()>0.001).any():
            raise ValueError("Invalid pair. Original preserved.")
    close,op=out.A_close_prob.notna(),out.A_open_prob.notna()
    report=pd.DataFrame(dict(fights=1,before=baseline,filled=close&~baseline,closing=close,opening=op,
                             both=close&op,missing_close=~close,missing_open=~op),index=idx).groupby(days.dt.year).sum()
    report.loc["Total"]=report.sum()
    print("Matched",len(matched),"wide fights | rows to review",len(review))
    print(report.to_string())
    gaps=pre.loc[~close|~op,["date","A","B"]].assign(missing_close=~close,missing_open=~op)
    audit=pd.DataFrame(review,columns=["bout_id","wide_index","reason"])
    if not audit.empty: print(audit.head(8).to_string(index=False))
    if not out.A_open_prob.notna().any() and not out.A_close_prob.notna().any():
        raise ValueError("No usable imported probabilities. No output written.")
    # Keep any unrelated columns and stage an atomic replacement in the same directory.
    with tempfile.NamedTemporaryFile(dir=proc,suffix=".tmp",delete=False) as fp:
        temp=Path(fp.name)
    try:
        out.to_csv(temp,index_label="bout_id",encoding="utf-8-sig",float_format="%.15g")
        check=keyed(read(temp))
        if check.index.tolist()!=idx.tolist(): raise ValueError("Output ID validation failed.")
        for c in required[:6]:
            np.testing.assert_allclose(number(check[c]),out[c],equal_nan=True,rtol=1e-12)
        if dest.exists() and dest.read_bytes()==temp.read_bytes():
            print("Unchanged:",dest)
        else:
            if dest.exists():
                backup=dest.with_name("ufc_odds_backup_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".csv")
                shutil.copy2(dest,backup)
                print("Backup:",backup)
            os.replace(temp,dest)
            print("Saved:",dest)
    finally:
        temp.unlink(missing_ok=True)
    return out,report,gaps,audit


if __name__ == "__main__":
    fill_ufc_odds()
