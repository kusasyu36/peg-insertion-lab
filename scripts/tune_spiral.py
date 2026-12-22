"""渦巻きの間隔と速さを、学習用の配置（g_train 240〜431、人工の推定のずれ）で選ぶ。進化戦略で学習した方策とも比べる。"""
import os,sys,json,numpy as np
from multiprocessing import Pool
sys.path.insert(0,'.'); os.environ['N_POOL']='600'
import scripts.train_rl as T
from peglab.grasp import run_grasp_episode
from peglab.policy import load_policy
IDX=range(240,432)  # 選ぶのに使った配置
def one(a):
    (pi,sp,ox,pol),k=a
    cfg,est,s=T.snapshot(k)
    if not isinstance(s,tuple): return 0,15.,0.
    est=dict(est,hole_xy=est['hole_xy']+np.array([ox,0]))
    net=None
    if pol:
        n=load_policy(f'models/{pol}.npz'); net=(lambda o:n(dict(o,f=np.zeros(3),tq=np.zeros(3)))) if 'noft' in pol else n
    t0=s[2]['t']; r=run_grasp_episode(cfg,est,release=False,resume=s,policy=net,residual=True,time_limit=t0+15,spiral_pitch=pi,spiral_speed=sp)
    return int(r.success),r.time-t0,r.max_force
if __name__=='__main__':
    C=[(.001,.06,0,'residual'),(.001,.06,0,'residual_noft'),(.001,.06,0,None)]
    C+=[(p,s,0,None) for p in(.0005,.0006,.0008) for s in(.09,.11,.13,.15)]
    J=[(c,k) for k in IDX for c in C]
    with Pool(8,initializer=T._init,initargs=(T.make_pool(),)) as p: R=np.array(p.map(one,J,chunksize=len(C))).reshape(len(IDX),len(C),3)
    np.save('results/spiral_tuning.npy',R)
    for j,c in enumerate(C):
        r=R[:,j]; ok=r[:,0]==1; print(c,f'成功 {ok.mean():.3f} 平均時間 {r[:,1].mean():.2f} 成功の中央 {np.median(r[ok,1]):.2f} 力 {np.median(r[:,2]):.1f} 報酬 {(5*r[:,0]-.5*r[:,1]-.05*np.maximum(r[:,2]-40,0)).mean():.2f}')
