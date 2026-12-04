"""Sparse fixed-effect logistic regression and site-clustered standardization."""
from dataclasses import dataclass
from dataclasses import field

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.optimize import linprog
from scipy.special import expit
from scipy.stats import t


@dataclass
class Fit:
    result: dict
    influence: pd.Series | None = None
    strata_margins: list = field(default_factory=list)
    coefficients: pd.Series | None = None
    covariance: pd.DataFrame | None = None


def estimable(d, columns):
    v=d.loc[d[columns].notna().all(axis=1)].copy()
    both=v.groupby('stratum',observed=True).is_import.transform('nunique').eq(2)
    varying=v.groupby('stratum',observed=True)[columns].transform('nunique').eq(2).all(axis=1)
    return v[both & varying].reset_index(drop=True)


def design(d, model, include_lab, interaction):
    n=len(d); idx=np.arange(n); imported=d.is_import.to_numpy(float)
    names=[]; pieces=[]; increments=[]; predictors=['is_import']
    def cat(col,drop_first):
        labels,codes=np.unique(d[col].astype(str),return_inverse=True)
        if drop_first:
            codes=codes-1; labels=labels[1:]
        rows=codes>=0
        tmp=sparse.csr_matrix((np.ones(rows.sum()),(idx[rows],codes[rows])),shape=(n,len(labels)))
        names.extend(f'{col}={k}' for k in labels)
        pieces.append(tmp); increments.append(sparse.csr_matrix(tmp.shape)); predictors.append(col)
    if model in ('Model 1','Model 2'):
        cat('stratum',False)
    else:
        names.append('intercept')
        pieces.append(sparse.csr_matrix(np.ones((n,1))))
        increments.append(sparse.csr_matrix((n,1)))
    names.append('is_import')
    pieces.append(sparse.csr_matrix(imported[:,None]));increments.append(sparse.csr_matrix(np.ones((n,1))))
    if model=='Model 2':
        for c in ['season','claim_model']+(['single_lab'] if include_lab else []):
            cat(c,True)
    if interaction:
        keys=np.unique(d.commodity)[1:]
        extra=sparse.csr_matrix(d.commodity.to_numpy()[:,None]==keys[None,:],dtype=float)
        pieces.append(extra.multiply(imported[:,None])); increments.append(extra)
        names.extend('import_x_'+str(c) for c in keys)
    x=sparse.hstack(pieces,format='csr'); dx=sparse.hstack(increments,format='csr')
    gram=(x.T@x).toarray()
    gram=gram/np.sqrt(np.maximum(gram.diagonal()[:,None]*gram.diagonal()[None,:],1))
    # A greedy Cholesky decomposition retains the a priori column sequence.
    chol=np.zeros_like(gram); keep=[]; drop=[]
    for j,name in enumerate(names):
        i=len(keep)
        v=linalg.solve_triangular(chol[:i,:i],gram[keep,j],lower=True,check_finite=False) if i else np.array([])
        residual=gram[j,j]-v@v
        if residual<1e-9:
            drop.append(name)
            continue
        chol[i,:i]=v; chol[i,i]=np.sqrt(residual); keep.append(j)
    return x[:,keep],dx[:,keep],[names[i] for i in keep],drop,predictors,len(names)


def separation(d,x,predictors,y):
    key=d.groupby(predictors,sort=False,observed=True).ngroup().to_numpy(np.int64)
    _,first=np.unique(key,return_index=True)
    counts=np.bincount(key); positives=np.bincount(key,weights=y)
    mixed=(positives>0)&(positives<counts)
    pure=~mixed
    if not pure.any():
        return 'none detected'
    lhs=x[first[pure],:].multiply(np.where(positives[pure]>0,1.0,-1.0)[:,None]).tocsr()
    eq=x[first[mixed],:] if mixed.any() else None
    fit=linprog(-np.asarray(lhs.sum(axis=0)).ravel(), A_ub=-lhs,b_ub=np.zeros(lhs.shape[0]),
                A_eq=eq,b_eq=np.zeros(eq.shape[0]) if eq is not None else None,bounds=(-1,1),method='highs')
    if not fit.success:
        return f'LP diagnostic failed {fit.status}'
    return 'separation' if fit.fun < -1e-6 else 'none detected'


def fit(d,outcome,model,label,include_lab=True,interaction=False):
    d=d.reset_index(drop=True)
    ng=d.groupby('is_import',observed=True)[outcome].agg(['size','sum']).reindex([0,1],fill_value=0)
    group_labs=d.groupby('is_import',observed=True).lab_support.mean().reindex([0,1])
    g=d.site_cluster.nunique()
    row=dict(label=label,outcome=outcome,model=model,n=len(d),n_dom=int(ng.loc[0,'size']),n_imp=int(ng.loc[1,'size']),
             events_dom=int(ng.loc[0,'sum']),events_imp=int(ng.loc[1,'sum']),strata=d.stratum.nunique(),
             commodities=d.commodity.nunique(),clusters=g,lab_overlap_dom=group_labs.loc[0],lab_overlap_imp=group_labs.loc[1],
             lab_included_requested=model=='Model 2' and include_lab,interaction=interaction,status='NOT ESTIMABLE')
    if not len(d) or (ng['sum']==0).any() or (ng['size']-ng['sum']==0).any() or g<4:
        row['reason']='Insufficient origin-specific outcome support or fewer than 4 site clusters'
        return Fit(row)
    y=d[outcome].to_numpy(float)
    x,dx,names,drop,predictors,columns_before=design(d,model,include_lab,interaction)
    p=x.shape[1]; row.update(rank=p,columns_before=columns_before,dropped_columns=' | '.join(drop),
                             lab_included=any(c.startswith('single_lab=') for c in names))
    if 'is_import' not in names or len(d)<=p:
        row['reason']='Import coefficient absent after fixed-order rank check'
        return Fit(row)
    sep=separation(d,x,predictors,y); row['separation']=sep
    if sep!='none detected':
        row['reason']=sep
        return Fit(row)
    beta=np.zeros(p); converged=False
    for iteration in range(1,101):
        eta=x@beta
        prob=expit(eta); w=prob*(1-prob)
        score=np.asarray(x.T@(y-prob)).ravel()
        info=(x.T@x.multiply(w[:,None])).toarray()
        try:
            step=linalg.solve(info,score,assume_a='pos',check_finite=False)
        except linalg.LinAlgError:
            row['reason']='Singular weighted information'
            return Fit(row)
        if np.max(abs(score))<1e-6 or np.max(abs(step))<1e-8:
            converged=True
            break
        ll=np.sum(y*eta-np.logaddexp(0,eta))
        for _ in range(30):
            prop=beta+step; eta_new=x@prop
            if np.sum(y*eta_new-np.logaddexp(0,eta_new))>=ll-1e-10:
                break
            step*=.5
        beta=prop
    eig=linalg.eigvalsh(info,check_finite=False)
    row.update(converged=converged,iterations=iteration,max_score=float(np.max(np.abs(score))),
      information_condition=float(eig[-1]/eig[0]) if eig[0]>0 else np.nan,max_abs_beta=float(max(abs(beta))),
      predicted_below_001=int(sum(prob<.001)),predicted_above_999=int(sum(prob>.999)),min_fitted=float(prob.min()),max_fitted=float(prob.max()))
    if not converged or max(abs(beta))>20 or eig[0]<=0 or row['information_condition']>1e12:
        row['reason']='Unstable coefficient or information / nonconvergence'
        return Fit(row)
    sites,code=np.unique(d.site_cluster.to_numpy(),return_inverse=True)
    group=sparse.csr_matrix((np.ones(len(d)),(code,np.arange(len(d)))),shape=(g,len(d)))
    score_cluster=(group@x.multiply((y-prob)[:,None])).toarray()
    a=linalg.cho_factor(info,lower=True,check_finite=False)
    influence=linalg.cho_solve(a,score_cluster.T,check_finite=False).T*np.sqrt((g/(g-1))*((len(d)-1)/(len(d)-p)))
    covariance=influence.T@influence
    ceig=linalg.eigvalsh(covariance,check_finite=False)
    ctol=max(ceig[-1],1.0)*np.finfo(float).eps*p
    row.update(cov_rank=int(sum(ceig>ctol)),cov_dim=p,cov_min_eig=float(ceig[0]),
               cov_max_eig=float(ceig[-1]),cov_psd=bool(ceig[0]>=-ctol),
               cov_symmetry_error=float(np.max(abs(covariance-covariance.T))))
    critical=t.ppf(.975,g-1)
    x0=x-dx.multiply(d.is_import.to_numpy()[:,None]); x1=x0+dx
    pr0=expit(x0@beta); pr1=expit(x1@beta)
    dom,imp=pr0.mean(),pr1.mean()
    grad0=np.asarray(x0.T@(pr0*(1-pr0))).ravel()/len(d)
    grad1=np.asarray(x1.T@(pr1*(1-pr1))).ravel()/len(d)
    inf0=influence@grad0; inf1=influence@grad1; infdiff=inf1-inf0
    se0=np.linalg.norm(inf0); se1=np.linalg.norm(inf1); se=np.linalg.norm(infdiff)
    i=names.index('is_import'); or_se=np.linalg.norm(influence[:,i])
    row.update(status='OK',reason='',dom_prob=dom,imp_prob=imp,rd=imp-dom,rd_lo=imp-dom-critical*se,rd_hi=imp-dom+critical*se,rd_se=se,
        dom_lo=max(0,dom-critical*se0),dom_hi=min(1,dom+critical*se0),imp_lo=max(0,imp-critical*se1),imp_hi=min(1,imp+critical*se1),
        OR=float(np.exp(beta[i])),OR_lo=float(np.exp(beta[i]-critical*or_se)),OR_hi=float(np.exp(beta[i]+critical*or_se)),
        loglik=float(np.sum(y*(x@beta)-np.logaddexp(0,x@beta))))
    margins=[]
    if interaction:
        for commodity,sub in d.groupby('commodity'):
            idx=sub.index.to_numpy()
            pg0,pg1=pr0[idx],pr1[idx]
            sg0=np.asarray(x0[idx].T@(pg0*(1-pg0))).ravel()/len(idx)
            sg1=np.asarray(x1[idx].T@(pg1*(1-pg1))).ravel()/len(idx)
            pw=critical*np.linalg.norm(influence@(sg1-sg0))
            effect=float(pg1.mean()-pg0.mean())
            ng=sub.groupby('is_import')[outcome].agg(['size','sum']).reindex([0,1])
            margins.append(dict(commodity=commodity,commodity_name=sub.commodity_name.iloc[-1],n=len(sub),
                n_dom=int(ng.loc[0,'size']),n_imp=int(ng.loc[1,'size']),events_dom=int(ng.loc[0,'sum']),events_imp=int(ng.loc[1,'sum']),
                strata=sub.stratum.nunique(),clusters=sub.site_cluster.nunique(),dom_prob=pg0.mean(),imp_prob=pg1.mean(),
                rd=effect,rd_lo=effect-pw,rd_hi=effect+pw,status='OK'))
    return Fit(row,pd.Series(infdiff,index=sites),margins,pd.Series(beta,index=names),pd.DataFrame(covariance,index=names,columns=names))


def paired_change(a,b,label):
    row=dict(contrast=label,status='NOT ESTIMABLE')
    if a.influence is None or b.influence is None:
        return row
    diff=b.result['rd']-a.result['rd']
    influence=b.influence.subtract(a.influence,fill_value=0)
    ci=t.ppf(.975,len(influence)-1)*np.linalg.norm(influence)
    row.update(status='OK',n=a.result['n'],change=diff,lo=diff-ci,hi=diff+ci,
        direction_flip=a.result['rd']*b.result['rd']<0,start=a.result['rd'],end=b.result['rd'])
    return row


def crude(d,outcome,scope):
    x=d[d[outcome].notna()].copy(); y=x[outcome].astype(float)
    n=x.groupby('is_import')[outcome].size().reindex([0,1],fill_value=0)
    k=x.groupby('is_import')[outcome].sum().reindex([0,1],fill_value=0)
    if n.min()==0:
        return dict(scope=scope,outcome=outcome,n_dom=n.loc[0],n_imp=n.loc[1],events_dom=k.loc[0],events_imp=k.loc[1])
    p=k/n
    x['influence']=(y-x.is_import.map(p))/x.is_import.map(n)
    mat=x.groupby(['site_cluster','is_import']).influence.sum().unstack(fill_value=0).reindex(columns=[0,1],fill_value=0)
    g=len(mat); critical=t.ppf(.975,g-1)*np.sqrt(g/(g-1))
    diff=p.loc[1]-p.loc[0]; wid=critical*np.linalg.norm(mat[1]-mat[0]); group_w=[critical*np.linalg.norm(mat[i]) for i in [0,1]]
    return dict(scope=scope,outcome=outcome,n_dom=n.loc[0],n_imp=n.loc[1],events_dom=k.loc[0],events_imp=k.loc[1],
      dom_prob=p.loc[0],imp_prob=p.loc[1],rd=diff,rd_lo=diff-wid,rd_hi=diff+wid,clusters=g,
      dom_lo=max(0,p.loc[0]-group_w[0]),dom_hi=min(1,p.loc[0]+group_w[0]),imp_lo=max(0,p.loc[1]-group_w[1]),imp_hi=min(1,p.loc[1]+group_w[1]))
