"""UFC odds manager: browse, compare, edit, and track reviewed disagreements.
Run from project root. No automatic backup files.
Closing odds are entered as a low/high range per fighter and averaged.
"""
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import csv
import os
import tempfile
import unicodedata
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC=ROOT/'data'/'processed'
ODDS=PROC/'ufc_odds.csv'
PREFIGHT=PROC/'ufc_prefight.csv'
MASTER=ROOT/'data/raw/ufc-master.csv'
WIDE=ROOT/'data/raw/ufcdata/ufc_all_fights_wide.csv'
LOG=PROC/'ufc_odds_manual_edits.csv'
REVIEWED=PROC/'ufc_odds_reviewed_disagreements.csv'

def norm(s):
    if pd.isna(s): return ''
    return ''.join(c for c in unicodedata.normalize('NFKD',str(s).casefold()) if c.isalnum())

def american(x):
    x=float(x)
    if not np.isfinite(x) or abs(x)<100: raise ValueError('Use American odds <= -100 or >= +100')
    return -x/(100-x) if x<0 else 100/(100+x)

def average_american(low,high):
    """Average two American prices in implied-probability space; return American odds."""
    prob=(american(low)+american(high))/2
    odds=-100*prob/(1-prob) if prob>0.5 else 100*(1-prob)/prob
    # Rounding also stops an even-money result landing at 99.999999.
    return round(odds,2)

def pair(a,b):
    x,y=american(a),american(b)
    if not .9<=x+y<=1.4:raise ValueError('Unusual combined implied probability; check prices')
    return x/(x+y),y/(x+y)

def fmt(x):return 'missing' if pd.isna(x) else f'{float(x):.4f}'
def key(d,a,b):return (d,tuple(sorted((norm(a),norm(b)))))

def atomic_csv(frame,path):
    temp=None
    try:
        with tempfile.NamedTemporaryFile('w',dir=path.parent,suffix='.tmp',encoding='utf-8-sig',newline='',delete=False) as f:
            temp=Path(f.name)
            frame.to_csv(f,index=False,float_format='%.15g')
        os.replace(temp,path)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)

class Manager:
    def __init__(self):
        for path in (ODDS,PREFIGHT,MASTER,WIDE):
            if not path.is_file():raise FileNotFoundError(f'{path} (run from project root)')
        self.odds=pd.read_csv(ODDS,dtype={'bout_id':str}).set_index('bout_id')
        self.pre=pd.read_csv(PREFIGHT,dtype={'bout_id':str,'A_id':str,'B_id':str}).set_index('bout_id')
        if not self.odds.index.is_unique or not self.pre.index.is_unique or set(self.odds.index)!=set(self.pre.index):
            raise ValueError('Invalid or mismatched bout IDs')
        for col in ('open_source','close_source','price_kind'):
            self.odds[col]=self.odds[col].astype('string')
        self.pre['day']=pd.to_datetime(self.pre.date,errors='coerce').dt.normalize()
        self.master=pd.read_csv(MASTER,usecols=['date','R_fighter','B_fighter','R_odds','B_odds'])
        self.master['day']=pd.to_datetime(self.master.date,errors='coerce').dt.normalize()
        self.wide=pd.read_csv(WIDE,usecols=['fight_id','event_date','f1_name','f2_name','f1_id','f2_id','f1_close_prob_novig','f2_close_prob_novig'],dtype={'fight_id':str,'f1_id':str,'f2_id':str})
        self.wide['day']=pd.to_datetime(self.wide.event_date,errors='coerce').dt.normalize()
        self.mkey=defaultdict(list)
        for j,r in self.master.iterrows():self.mkey[key(r.day,r.R_fighter,r.B_fighter)].append(j)
        self.wid=defaultdict(list)
        for j,r in self.wide.iterrows():
            if pd.notna(r.fight_id):self.wid[str(r.fight_id).lower()].append(j)
        self.reviewed={}
        if REVIEWED.exists():
            with REVIEWED.open(encoding='utf-8-sig',newline='') as f:
                self.reviewed={r['bout_id']:r for r in csv.DictReader(f) if r.get('bout_id')}

    def persist_reviewed(self):
        cols=['bout_id','reviewed_at','reason','notes']
        atomic_csv(pd.DataFrame([{k:r.get(k,'') for k in cols} for r in self.reviewed.values()],columns=cols),REVIEWED)

    def mark(self,bid,reason,notes):
        prior=self.reviewed.get(bid)
        self.reviewed[bid]=dict(bout_id=bid,reviewed_at=datetime.now().isoformat(timespec='seconds'),reason=reason,notes=notes)
        try:self.persist_reviewed()
        except Exception:
            if prior is None:self.reviewed.pop(bid,None)
            else:self.reviewed[bid]=prior
            raise
        print('Marked reviewed; hidden from Option 4.')

    def review_action(self,bid):
        if bid in self.reviewed:
            print('Reviewed:',self.reviewed[bid]['notes'])
            if input('Remove review mark? ').strip():
                previous=self.reviewed.pop(bid)
                try:self.persist_reviewed()
                except Exception:self.reviewed[bid]=previous;raise
                print('Review mark removed.')
            return
        print('This marks a fight reviewed WITHOUT editing odds.')
        note=input('Review note (required): ').strip()
        if note and input('Mark reviewed? ').strip():self.mark(bid,'manual_review',note)

    def comparison(self,bid,show=False):
        p=self.pre.loc[bid]
        mk=self.mkey.get(key(p.day,p.A,p.B),[])
        wk=self.wid.get(str(bid).lower(),[])
        ma=ua=None
        if len(mk)==1:
            r=self.master.loc[mk[0]]
            if (norm(r.R_fighter),norm(r.B_fighter))==(norm(p.A),norm(p.B)):
                a,b=r.R_odds,r.B_odds
            elif (norm(r.R_fighter),norm(r.B_fighter))==(norm(p.B),norm(p.A)):
                a,b=r.B_odds,r.R_odds
            else:a=b=np.nan
            try:ma=pair(a,b)[0]
            except (ValueError,TypeError):pass
            if show:print(' UFC-master:',f'A {a}, B {b}, no-vig A {ma:.4f}' if ma is not None else 'missing/invalid')
        elif show:print(' UFC-master: no unique name/date match')
        if len(wk)==1:
            r=self.wide.loc[wk[0]]
            ai,bi=str(p.A_id).lower(),str(p.B_id).lower()
            i1,i2=str(r.f1_id).lower(),str(r.f2_id).lower()
            fwd=i1==ai and i2==bi
            rev=i1==bi and i2==ai
            if fwd!=rev and r.day==p.day:
                c1=pd.to_numeric(r.f1_close_prob_novig,errors='coerce')
                c2=pd.to_numeric(r.f2_close_prob_novig,errors='coerce')
                if np.isfinite(c1) and np.isfinite(c2) and 0<c1<1 and 0<c2<1 and abs(c1+c2-1)<.005:
                    ua=(c1 if fwd else c2)/(c1+c2)
                    if show:print(f' UFCdata close: A {ua:.4f} | {r.f1_name} vs {r.f2_name}')
                elif show:print(' UFCdata close: missing/invalid')
            elif show:print(' UFCdata: identity/date mismatch; review manually')
        elif show:print(' UFCdata: no unique fight ID')
        if show and ma is not None and ua is not None:
            print(f' Difference: {100*(ma-ua):+.2f} percentage points (master - UFCdata)')
        return ma,ua

    def display(self,bid):
        p=self.pre.loc[bid];o=self.odds.loc[bid]
        print(f'\n{p.day.date()} | {p.A} [A] vs {p.B} [B] | {bid}')
        for phase in ('open','close'):
            print(f' {phase}: A {fmt(o[f"A_{phase}_prob"])} | B {fmt(o[f"B_{phase}_prob"])} | source {o[f"{phase}_source"]}')
        print(' A_odds:',o.A_odds,'B_odds:',o.B_odds,'kind:',o.price_kind)
        if bid in self.reviewed:print(' REVIEWED:',self.reviewed[bid]['notes'])
        self.comparison(bid,True)

    def discrepancies(self):
        out=[]
        for bid in self.pre.index:
            if bid in self.reviewed:continue
            ma,ua=self.comparison(bid)
            if ma is not None and ua is not None:out.append((bid,100*abs(ma-ua)))
        return sorted(out,key=lambda x:-x[1])

    def missing(self,phase):
        op=self.odds[['A_open_prob','B_open_prob']].notna().all(axis=1)
        cl=self.odds[['A_close_prob','B_close_prob']].notna().all(axis=1)
        mask=~(op&cl) if phase=='either' else (~op if phase=='open' else ~cl)
        return sorted(self.odds.index[mask],key=lambda bid:(self.pre.at[bid,'day'],bid))

    def save_edit(self,bid,phase,aa,bb,pa,pb,source,before):
        for ph in ('open','close'):
            x=pd.to_numeric(self.odds[f'A_{ph}_prob'],errors='coerce')
            y=pd.to_numeric(self.odds[f'B_{ph}_prob'],errors='coerce')
            if not x.notna().equals(y.notna()) or ((x+y-1).abs()>0.001).any():
                raise ValueError('Invalid probability pairs')
        output=self.odds.reset_index()
        atomic_csv(output,ODDS)
        # Append edit history; original source files are never changed.
        cols=['timestamp','bout_id','phase','A_name','B_name','A_american','B_american','A_prob_novig','B_prob_novig','source','previous_A_prob','previous_B_prob','backup_file']
        row=dict(timestamp=datetime.now().isoformat(timespec='seconds'),bout_id=bid,phase=phase,A_name=self.pre.at[bid,'A'],B_name=self.pre.at[bid,'B'],A_american=aa,B_american=bb,A_prob_novig=pa,B_prob_novig=pb,source=source,previous_A_prob=before.at[bid,f'A_{phase}_prob'],previous_B_prob=before.at[bid,f'B_{phase}_prob'],backup_file='')
        with LOG.open('a',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols)
            if f.tell()==0:writer.writeheader()
            writer.writerow(row)

    def ask_price(self,label):
        """Prompt until valid American odds are entered; None if blank (cancel)."""
        while True:
            text=input(f'{label}: ').strip()
            if not text:return None
            try:
                value=float(text)
                american(value)
                return value
            except ValueError:print('Invalid odds. Enter a number <= -100 or >= +100.')

    def ask_range(self,name,side):
        """Return (average, low, high) for one fighter, or None if cancelled."""
        low=self.ask_price(f'{side} ({name}) low')
        if low is None:return None
        high=self.ask_price(f'{side} ({name}) high')
        if high is None:return None
        avg=average_american(low,high)
        print(f'  {side} average: {avg:+.2f}')
        return avg,low,high

    def edit(self,bid,phase):
        p=self.pre.loc[bid]
        print(f'\n{phase.upper()} American odds for {p.A} [A] and {p.B} [B]')
        span=''
        if phase=='close':
            print('Enter the low and high closing price for each fighter. Blank cancels.')
            ra=self.ask_range(p.A,'A')
            if ra is None:return
            rb=self.ask_range(p.B,'B')
            if rb is None:return
            aa,bb=ra[0],rb[0]
            span=f'range A {ra[1]:+g}/{ra[2]:+g}, B {rb[1]:+g}/{rb[2]:+g} | '
        else:
            print('Enter both American prices, e.g. -150 and +130. Blank cancels.')
            aa=self.ask_price(f'A ({p.A})')
            if aa is None:return
            bb=self.ask_price(f'B ({p.B})')
            if bb is None:return
        try:pa,pb=pair(aa,bb)
        except ValueError as exc:print('Invalid:',exc);return
        source=input('Source name/URL (required): ').strip()
        if not source:print('Cancelled.');return
        source=span+source
        print(f'Proposed {phase}: A {aa:+g}, B {bb:+g} -> no-vig A {pa:.4f}, B {pb:.4f}')
        print('Current:',fmt(self.odds.at[bid,f'A_{phase}_prob']),fmt(self.odds.at[bid,f'B_{phase}_prob']))
        if not input('Save? ').strip():return
        before=self.odds.copy(deep=True)
        self.odds.at[bid,f'A_{phase}_prob']=pa
        self.odds.at[bid,f'B_{phase}_prob']=pb
        self.odds.at[bid,f'{phase}_source']='manual:'+source[:180]
        if phase=='close':
            self.odds.at[bid,'A_odds']=aa
            self.odds.at[bid,'B_odds']=bb
            self.odds.at[bid,'price_kind']='manual_american_close'
        try:self.save_edit(bid,phase,aa,bb,pa,pb,source,before)
        except Exception as exc:self.odds=before;print('Save failed:',exc);return
        print('Odds saved to ufc_odds.csv (no backup created).')
        if phase=='close':
            try:self.mark(bid,'manual_closing_edit',source)
            except Exception as exc:print('Odds saved, but review flag failed:',exc)

    def inspect(self,bid):
        while True:
            self.display(bid)
            print('\n[o] Enter opening odds  [c] Enter closing odds (low/high range)')
            print('[r] Mark/unmark reviewed  [b] Back')
            action=input('Choice: ').strip().lower()
            if action=='b':return
            if action=='r':self.review_action(bid)
            if action in ('o','c'):self.edit(bid,'open' if action=='o' else 'close')

    def browse(self,items,disagreements=False):
        if not items:print('No fights found.');return
        page=0;size=15
        while True:
            if disagreements:
                items=[x for x in items if x[0] not in self.reviewed]
                if not items:print('No unreviewed disagreements left in this list.');return
            page=min(page,(len(items)-1)//size)
            print(f'\n{len(items)} fights | page {page+1}/{(len(items)+size-1)//size}')
            for j,item in enumerate(items[page*size:(page+1)*size],page*size+1):
                bid=item[0] if disagreements else item
                p=self.pre.loc[bid]
                extra=f' | {item[1]:.2f} pp' if disagreements else ''
                print(f'{j:4d}. {p.day.date()} | {p.A} vs {p.B}{extra}')
            action=input('Fight # / n next / p previous / q back: ').strip().lower()
            if action=='q':return
            if action=='n':page=min(page+1,(len(items)-1)//size);continue
            if action=='p':page=max(0,page-1);continue
            if action.isdigit() and 1<=int(action)<=len(items):
                item=items[int(action)-1]
                self.inspect(item[0] if disagreements else item)
            else:print('Invalid selection.')

    def search(self):
        query=input('Fighter name or bout ID: ').strip().casefold()
        if not query:return
        matches=[bid for bid,p in self.pre.iterrows() if query in str(bid).casefold() or query in str(p.A).casefold() or query in str(p.B).casefold()]
        self.browse(sorted(matches,key=lambda bid:(self.pre.at[bid,'day'],bid)))

    def run(self):
        while True:
            print('\n'+'='*55+'\n UFC ODDS MANAGER | '+str(len(self.odds))+' fights\n'+'='*55)
            print('1. Missing opening OR closing odds')
            print('2. Missing opening odds')
            print('3. Missing closing odds')
            print('4. UNREVIEWED closing disagreements (UFC-master vs UFCdata)')
            print('5. Search fighter / fight ID')
            print('6. Exit')
            print('Reviewed fights:',len(self.reviewed))
            choice=input('Select: ').strip()
            if choice in ('1','2','3'):
                self.browse(self.missing({'1':'either','2':'open','3':'close'}[choice]))
            elif choice=='4':
                try:
                    text=input('Minimum difference in percentage points [5]: ').strip()
                    limit=float(text) if text else 5.
                    if not np.isfinite(limit) or limit<0:raise ValueError()
                    self.browse([x for x in self.discrepancies() if x[1]>=limit],True)
                except ValueError:print('Enter a nonnegative number.')
            elif choice=='5':self.search()
            elif choice=='6':return
            else:print('Invalid choice.')

if __name__=='__main__':
    try:Manager().run()
    except (KeyboardInterrupt,EOFError):print('\nExited.')