"""What each family of cuts adds to the lower bound, and how planning time grows with the horizon."""
import numpy as np, time, sys; from planners import *; from ports import *; from demand import certificate
if __name__=="__main__":
    print('gap to the bound of Theorem 3(a) in % by cuts used, mean of 4 cases (2 ports, seeds 1-2)')
    for nu in (0.,.05):
        for q in (.01,.02,.05,.10):
            A=[]
            for p in PORTS:
                for s in (1,2):
                    I=generate(p,(q,1-7/16),s,nu=nu); P=plan(I); z=judge(I,P['x']).real; H=Graph(I,classes=32); H.solve(P['x']); g=H.graph()
                    A.append([100*(z/lower_bound(I,g,**k)['safe']-1) for k in (dict(cuts=False),dict(imitate=False),dict())]+[100*certificate(I,P)])
            print('nu %.2f q %.2f | none %.2f share %.2f all %.2f | reported by planner %.2f'%((nu,q)+tuple(np.mean(A,0))),flush=True)
    print('horizon')
    for T in (14,28,56,84):
        for nu in ((0.,.05) if T<84 else (0.,)):
            I=generate('Sydney',(.02,1-7/16),1,T=T,nu=nu); t=time.time(); P=plan(I); t=time.time()-t; E=judge(I,P['x']); S=Graph(I); S.solve(P['x']); t1=time.time(); [S.solve(P['x']*1.001) for _ in range(20)]; t1=(time.time()-t1)/20
            print('T %d nu %.2f plan %.1f s one solve %.1f ms states %d iterations %d gap %.2f gain %.3f'%(T,nu,t,1000*t1,S.nodes,S.iterations,100*(E.real/P['lb']-1),100*E.gain/E.real),flush=True)
