import numpy as np, cdlib as cd
# --- ROCK2: order conditions and stability interval
for idx in [0,5,14,25,40,45]:
    st=cd.R2_MS[idx]+2
    e=1e-3; z=np.array([-2*e,-e,0,e,2*e]); R=cd.stab_poly(cd.rock2_step,z,idx=idx)
    d1=(R[3]-R[1])/(2*e); d2=(R[3]-2*R[2]+R[1])/e**2
    zz=-np.linspace(0,1.2*st**2,400001); Rz=np.abs(cd.stab_poly(cd.rock2_step,zz,idx=idx))
    bad=np.nonzero(Rz>1+1e-9)[0]; L=-zz[bad[0]] if len(bad) else np.inf
    print(f"ROCK2 stages {st:3d}: R(0)={R[2]:.12f} R'={d1:.8f} R''={d2:.6f}  stab. length/s^2={L/st**2:.4f}")
# --- RKC2: stage form vs closed form, beta
for s in [5,20,80]:
    w0=1+2/13/s**2; T,dT,d2T=cd._cheb_T(s,w0); w1=dT[s]/d2T[s]; bs=d2T[s]/dT[s]**2
    beta=cd.rkc2_beta(s); z=-np.linspace(0,beta,2001)
    from numpy.polynomial import chebyshev as Ch
    c=np.zeros(s+1); c[s]=1; closed=(1-bs*T[s])+bs*Ch.chebval(w0+w1*z,c)
    st=cd.stab_poly(cd.rkc2_step,z,s=s)
    print(f"RKC2 s={s}: stage-vs-closed {np.max(np.abs(st-closed)):.2e}, beta/s^2={beta/s**2:.4f}, max|R| on interval {np.max(np.abs(st)):.6f}")
# --- CD on the two-band problem of v8 (Table 1)
rng=np.random.default_rng(20261113)
lam=np.concatenate([-np.linspace(0.02,10,120),-np.linspace(900,1000,280)]); n=lam.size
v=rng.standard_normal(n); v/=np.linalg.norm(v); h=0.05; Lam=1000.0
pr=cd.lanczos_probe(lambda x:lam*x, v, 48)
ex=np.exp(h*lam)*v
print("probe m=",pr['m'])
for s in [9,12,16,20,24]:
    out=[]
    for meas in ['probe','interval']:
        r=cd.smallest_stable(cd.make_fit(pr,h,Lam,s,measure=meas))
        if r is None: out.append("  none   "); continue
        y,mint=cd.clenshaw_apply(lambda x:lam*x,Lam,r['at'],v,monitor=True)
        out.append(f"{np.linalg.norm(y-ex)/np.linalg.norm(ex):.2e} (eta={r['eta']:.0e},rho-1={r['rho']-1:.0e},Mint={mint:.1f})")
    ok=cd.rkc2_beta(s)>=h*Lam
    rk=np.linalg.norm(cd.stab_poly(cd.rkc2_step,h*lam,s=s)*v-ex)/np.linalg.norm(ex) if ok else np.nan
    i=cd.rock2_index(stages=s); st=cd.R2_MS[i]+2
    ro=np.linalg.norm(cd.stab_poly(cd.rock2_step,h*lam,idx=i)*v-ex)/np.linalg.norm(ex)
    D=cd.delta_indicator(pr,h,s)[0]
    print(f"s={s:2d} CD {out[0]} | interval {out[1]} | RKC2 {rk:.2e} | ROCK2({st}) {ro:.2e} | Delta_s={D:.2e}")
