"""V37 (locale): stima migliore della scala della coppia + decodifica allineata alla metrica (massa entro il raggio 0.1 x scala).
La scala vera = 1.1 x lato maggiore del box di TUTTI i punti target validi delle query della coppia (nota solo sul train).
Stimatore: regressione su log(scala) da estensioni robuste della massa di probabilità delle mappe della coppia + geometria di ROI/sorgente. Nested per fold."""
import sys, zipfile, io, json, pickle, torch, lightgbm as lgb
from sklearn.linear_model import RidgeCV
sys.argv = ['x']
exec(open('v36_epck.py').read().split("if __name__ == '__main__':")[0])
CACHE = OUTD / 'v37_B.pkl'
if CACHE.is_file(): BO, BT = pickle.load(open(CACHE, 'rb'))
else:
    BO = np.stack([bmap(q) for q in D.id]).astype(np.float32); BT = np.stack([bmap(q) for q in DT.id]).astype(np.float32); pickle.dump((BO, BT), open(CACHE, 'wb'))
def pair_feats(frame, Bs, CX):
    rows = {}; fr = frame.reset_index(drop=True); peak = np.array([g2p(p, local_argmax(Bs[i], 0.2)) for i, p in enumerate(fr.pair_id)], np.float32); sh0 = solo(CX, fr, peak)[1]
    for pid, g in fr.groupby('pair_id', sort=False):
        ix = g.index.to_numpy(); m = BOX25[pid]; x0, y0, x1, y1 = m['tbox']; cw, chh = (x1 - x0) / G, (y1 - y0) / G; pr = PAIRS[pid]
        sxy = np.asarray(js.loads(pr['source_xy']) if isinstance(pr['source_xy'], str) else pr['source_xy'], float).reshape(-1, 2); qs = [QIDX[q] for q in g.id]
        f = {'sh0': sh0[ix[0]], 'tw': x1 - x0, 'th': y1 - y0, 'timg': max(pr['target_size']), 'simg': max(pr['source_size']), 'nq': len(ix), 'nk': len(sxy)}
        f['s_ext_all'] = max(sxy.max(0) - sxy.min(0)); f['s_ext_q'] = max(sxy[qs].max(0) - sxy[qs].min(0)) if len(qs) > 1 else 0.0
        sb = m['sbox']; f['sroi'] = max(sb[2] - sb[0], sb[3] - sb[1]); f['pk_ext'] = max(peak[ix].max(0) - peak[ix].min(0)) if len(ix) > 1 else 0.0
        for tau in (1.0, 2.5):
            H = np.zeros((G, G))
            for i in ix: P = np.exp((Bs[i] - Bs[i].max()) / tau); H += P / P.sum()
            H /= H.sum(); mx, my = H.sum(0), H.sum(1); cx_, cy_ = np.cumsum(mx), np.cumsum(my)
            for lo in (0.02, 0.05, 0.10):
                ex = (np.searchsorted(cx_, 1 - lo) - np.searchsorted(cx_, lo)) * cw; ey = (np.searchsorted(cy_, 1 - lo) - np.searchsorted(cy_, lo)) * chh; f[f'ext_{tau}_{lo}'] = max(ex, ey); f[f'extmin_{tau}_{lo}'] = min(ex, ey)
        # unione dei picchi forti (fino a 3 per query, con almeno il 40% del valore del primo)
        pts = []
        for i in ix:
            Bz = Bs[i].copy(); P = np.exp((Bz - Bz.max()) / 1.5); P /= P.sum(); first = None
            for _ in range(3):
                j = int(P.argmax()); yy, xx = divmod(j, G); v = P[yy, xx]
                if first is None: first = v
                if v < 0.4 * first: break
                pts.append(g2p(pid, (float(xx), float(yy)))); P[max(0, yy - 2):yy + 3, max(0, xx - 2):xx + 3] = 0
        pts = np.array(pts); f['mp_ext'] = max(pts.max(0) - pts.min(0)) if len(pts) > 1 else 0.0; f['mp_n'] = len(pts) / len(ix)
        rows[pid] = f
    return pd.DataFrame.from_dict(rows, orient='index')
FO = pair_feats(D, BO, CXo); FT = pair_feats(DT, BT, CXt)
sc_pair = D.groupby('pair_id', sort=False).apply(lambda g: GTD[g.id.iloc[0]][1]); fold_pair = pd.Series(folds, index=D.pair_id.to_numpy()).groupby(level=0).first()
FO = FO.loc[sc_pair.index]; y = np.log(sc_pair.to_numpy()); pf = fold_pair.loc[sc_pair.index].to_numpy()
LOGC = [c for c in FO.columns if c not in ('nq', 'nk', 'mp_n')]
def X_(F):
    X = F.copy()
    for c in LOGC: X[c] = np.log(np.maximum(X[c].astype(float), 4.0))
    return X
XO, XT = X_(FO), X_(FT)
def fit_pred(Xtr, ytr, Xte):
    r = RidgeCV(alphas=(0.1, 1, 10, 100)).fit(Xtr, ytr); p1 = r.predict(Xte)
    g = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=12, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=5, verbosity=-1, random_state=1, n_jobs=4).fit(Xtr, ytr); p2 = g.predict(Xte)
    return (p1 + p2) / 2
oof = np.zeros(len(y))
for f in range(5): oof[pf == f] = fit_pred(XO[pf != f], y[pf != f], XO[pf == f])
pt = fit_pred(XO, y, XT)
base = np.log(FO.sh0.to_numpy()); print('errore |log(stima/vera)|: scala attuale mediana', np.median(np.abs(base - y)).round(3), 'media', np.abs(base - y).mean().round(3), '| nuova (nested) mediana', np.median(np.abs(oof - y)).round(3), 'media', np.abs(oof - y).mean().round(3))
print('rapporto stima/vera, quantili 10-50-90: attuale', np.quantile(np.exp(base - y), [.1, .5, .9]).round(2), '| nuova', np.quantile(np.exp(oof - y), [.1, .5, .9]).round(2))
shO = pd.Series(np.exp(oof), index=sc_pair.index).loc[D.pair_id].to_numpy(); shT = pd.Series(np.exp(pt), index=FT.index).loc[DT.pair_id].to_numpy()
pickle.dump((shO, shT, FO, FT), open(OUTD / 'v37_scale.pkl', 'wb'))
def decode(frame, Bs, sh, tau, rho, mix=(1.0,)):
    out = np.zeros((len(frame), 2), np.float32)
    for i, row in enumerate(frame.itertuples()):
        x0, y0, x1, y1 = BOX25[row.pair_id]['tbox']; cw, chh = (x1 - x0) / G, (y1 - y0) / G; P = np.exp((Bs[i] - Bs[i].max()) / tau); P /= P.sum()
        M = sum(disk_mass(P, rho * k * sh[i] / cw, rho * k * sh[i] / chh) for k in mix) / len(mix); out[i] = g2p(row.pair_id, sub(M))
    return out
OK = pickle.load(open(OUTD / 'v36_ok.pkl', 'rb'))[1]; ref = OKc_ref = OK[('peak',)]            # V32S = picco + centroide
VV = [(t, r, mx) for t in (1.0, 1.5) for r in (0.06, 0.08, 0.10) for mx in ((1.0,), (0.8, 1.0, 1.2))]; RES = {}; rows = []
for v in VV:
    o = ok_of(decode(D, BO, shO, v[0], v[1], v[2])); RES[v] = o; rows.append({'tau': v[0], 'rho': v[1], 'mix': len(v[2]), 'corrette': o.sum(), 'vs V32S': o.sum() - ref.sum(), 'CI': boot_ci(o, ref), 'per fold': [int(o[folds == f].sum() - ref[folds == f].sum()) for f in range(5)]})
pd.set_option('display.width', 200); print(pd.DataFrame(rows).to_string(index=False))
fin = np.zeros(N, int); ch = []
for f in range(5):
    tr = folds != f; best = max([('ref',)] + VV, key=lambda v: (ref if v == ('ref',) else RES[v])[tr].sum()); ch.append(best); fin[folds == f] = (ref if best == ('ref',) else RES[best])[folds == f]
print(f'NESTED (scala nested + scelta nested di tau/rho): {fin.sum()} scelte {ch} | vs V32S ({ref.sum()}) {int(fin.sum() - ref.sum()):+d} CI {boot_ci(fin, ref)} | per fold {[int(fin[folds == f].sum() - ref[folds == f].sum()) for f in range(5)]}')
pickle.dump((RES, ch), open(OUTD / 'v37_res.pkl', 'wb'))
