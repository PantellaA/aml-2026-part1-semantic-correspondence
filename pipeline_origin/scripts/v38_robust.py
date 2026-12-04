"""V38 (locale): decodifica allineata alla metrica con scala prudente (la sovrastima costa, la sottostima quasi no)."""
import sys, pickle, torch
sys.argv = ['x']
exec(open('v36_epck.py').read().split("if __name__ == '__main__':")[0])
BO, BT = pickle.load(open(OUTD / 'v37_B.pkl', 'rb')); shO, shT, FO, FT = pickle.load(open(OUTD / 'v37_scale.pkl', 'rb')); ref = pickle.load(open(OUTD / 'v36_ok.pkl', 'rb'))[1][('peak',)]
oldO = FO.sh0.loc[D.pair_id].to_numpy(); oldT = FT.sh0.loc[DT.pair_id].to_numpy()
def scale_var(new, old, kind, c):
    if kind == 'shrink': return new * c
    if kind == 'cap': return np.minimum(new, c * old)                      # mai oltre c volte la stima "vecchia" (estensione delle predizioni)
    if kind == 'geo': return np.sqrt(np.minimum(new, c * old) * np.maximum(old, 1.0))
def decode(frame, Bs, sh, tau, rho):
    out = np.zeros((len(frame), 2), np.float32)
    for i, row in enumerate(frame.itertuples()):
        x0, y0, x1, y1 = BOX25[row.pair_id]['tbox']; cw, chh = (x1 - x0) / G, (y1 - y0) / G; P = np.exp((Bs[i] - Bs[i].max()) / tau); P /= P.sum()
        out[i] = g2p(row.pair_id, sub(disk_mass(P, rho * sh[i] / cw, rho * sh[i] / chh)))
    return out
VV = [(k, c, t, r) for (k, c) in (('shrink', 1.0), ('shrink', 0.85), ('shrink', 0.7), ('cap', 1.15), ('cap', 1.3), ('cap', 1.5), ('geo', 1.5)) for (t, r) in ((1.0, 0.08), (1.0, 0.10), (1.5, 0.08))]
RES = {}; ANC = {}; rows = []; sc = np.array([GTD[q][1] for q in D.id])
for v in VV:
    s_ = scale_var(shO, oldO, v[0], v[1]); A_ = decode(D, BO, s_, v[2], v[3]); o = ok_of(A_); RES[v] = o; ANC[v] = A_
    rows.append({'scala': f'{v[0]} {v[1]}', 'tau': v[2], 'rho': v[3], 'corrette': o.sum(), 'vs V32S': o.sum() - ref.sum(), 'CI': boot_ci(o, ref), 'per fold': [int(o[folds == f].sum() - ref[folds == f].sum()) for f in range(5)], 'q90 stima/vera': round(float(np.quantile(s_ / sc, .9)), 2)})
pd.set_option('display.width', 220); print(pd.DataFrame(rows).to_string(index=False))
fin = np.zeros(N, int); ch = []
for f in range(5):
    tr = folds != f; best = max([('ref',)] + VV, key=lambda v: (ref if v == ('ref',) else RES[v])[tr].sum()); ch.append(best); fin[folds == f] = (ref if best == ('ref',) else RES[best])[folds == f]
print(f'NESTED: {fin.sum()} scelte {ch} | vs V32S ({ref.sum()}) {int(fin.sum() - ref.sum()):+d} CI {boot_ci(fin, ref)} | per fold {[int(fin[folds == f].sum() - ref[folds == f].sum()) for f in range(5)]}')
pickle.dump((RES, ch, VV), open(OUTD / 'v38_res.pkl', 'wb'))
