import argparse
import numpy as np
import pandas as pd
from data_loader import root_path,load_training,read
from ufc_final_four import final_four

def forecast(pre,odds,lab):
    pre=pre.copy(); pre.date=pd.to_datetime(pre.date); pre=pre.loc[pre.date<='2026-10-10'].sort_values(['date','bout_id']); odds=odds.loc[pre.index]; lab=lab.loc[pre.index]
    y=lab.target_A_win.astype(int).to_numpy(); probs=odds[['A_open_prob','B_open_prob','A_close_prob','B_close_prob']].astype(float); paired=probs.notna().all(axis=1).to_numpy(); L=np.log(probs[['A_open_prob','A_close_prob']].to_numpy()/(1-probs[['A_open_prob','A_close_prob']].to_numpy())); I=np.flatnonzero(paired & pre.date.ge('2022-01-01').to_numpy()); m=np.minimum(pre.A_prior_core_minutes.astype(float),pre.B_prior_core_minutes.astype(float)); F=pd.DataFrame({'control_shrink_30':(pre.A_control_share.astype(float)-pre.B_control_share.astype(float))*m/(m+30)},index=pre.index); pred=final_four(pre,F,L,y,paired,I)['Hybrid V1']; return pred,y[I]
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--root'); root=root_path(a.parse_args().root); p=root/'data/processed'; x,y=load_training(root); pre=read(p/'ufc_prefight.csv'); odds=read(p/'ufc_odds.csv'); pd.testing.assert_frame_equal(x[pre.columns],pre); pd.testing.assert_frame_equal(x[odds.columns],odds.loc[x.index]); old,t=forecast(pre,odds,y); new,u=forecast(x,x,y); np.testing.assert_array_equal(t,u); np.testing.assert_allclose(old,new,rtol=0,atol=1e-12); q=new.to_numpy(); correct=np.where(q==.5,.5,(q>.5)==u).sum(); print(dict(n=len(q),correct=float(correct),accuracy=100*correct/len(q),brier=np.mean((q-u)**2),log_loss=-np.mean(u*np.log(q)+(1-u)*np.log1p(-q)))); print('PASS: legacy and unified forecasts identical')
