"""V45 in locale: mappe V44 (base, L4, L8) + V45 (base, L4, L4x, RL4, L4+RL4) -> mix a scala base, decodifica V38; confronto con V38S e V44S.
Uso: python3 v45_fuse.py <AML_V44_LORA.zip> <AML_V45_LORA2.zip> [mix:c per scrivere la submission]"""
import sys, pickle, torch, zipfile, io, json
Z44, Z45, Z46, Z49, Z51 = sys.argv[1:6]; WRITE = sys.argv[6] if len(sys.argv) > 6 else None; sys.argv = ['x']
exec(open('v38_robust.py').read().split("VV = [(k, c, t, r)")[0])
v38 = pickle.load(open(OUTD / 'v38_res.pkl', 'rb'))[0][('shrink', 0.7, 1.0, 0.1)]
MO, MT = {}, {}
for zp, tag in ((Z44, 'v44'), (Z45, 'v45'), (Z46, 'v46'), (Z49, 'v49'), (Z51, 'v51')):
    z = zipfile.ZipFile(zp); A_ = np.load(io.BytesIO(z.read(f'{tag}_maps.npz'))); A_ = {k: A_[k] for k in A_.files}; META = json.loads(z.read(f'{tag}_meta.json'))
    if tag == 'v51': print('meta V51:', {k: META[k] for k in ('vars', 'skipped', 'radio_ok', 'radio_why', 'diag', 'hours')})
    R_ = {q: i for i, q in enumerate(pd.read_csv(io.BytesIO(z.read(f'{tag}_index.csv')), keep_default_na=False).id)}
    def mp(i, v):
        g_ = lambda k: zs(deq(A_[k][i], A_[k + '_lh'][i])); return g_(f'own_{v}') + 3 * g_(f'avg_E3_{v}') + g_(f'avg_BW_{v}')
    for v in META['vars']:
        MO[f'{tag}:{v}'] = np.stack([mp(R_[q], v) for q in D.id]); MT[f'{tag}:{v}'] = np.stack([mp(R_[q], v) for q in DT.id])
print('differenza base V44 / V45 (max assoluto, OOF):', float(np.abs(MO['v44:base'] - MO['v45:base']).max()))
def mix(M, ws, c=1.0):
    s0 = M['v44:base'].std(axis=(1, 2), keepdims=True); Z = sum(w * M[v] for v, w in ws.items()); Z = (Z - Z.mean(axis=(1, 2), keepdims=True)) / (Z.std(axis=(1, 2), keepdims=True) + 1e-6); return Z * s0 * c
def dec(frame, Z, sh):
    out = np.zeros((len(frame), 2), np.float32)
    for i, row in enumerate(frame.itertuples()):
        x0, y0, x1, y1 = BOX25[row.pair_id]['tbox']; cw, chh = (x1 - x0) / G, (y1 - y0) / G; P = np.exp(Z[i] - Z[i].max()); P /= P.sum()
        out[i] = g2p(row.pair_id, sub(disk_mass(P, 0.07 * sh[i] / cw, 0.07 * sh[i] / chh)))
    return out
has = lambda *ks: all(k in MO for k in ks)
B46 = {'v44:base': 1, 'v44:L4': 1, 'v44:L8': 1, 'v45:RL4': 1, 'v45:L4+RL4': 1, 'v46:L4+RR': 1}
V49 = [k for k in MO if k.startswith('v49:')]; V50 = [k for k in MO if k.startswith('v51:')]
B49 = {**B46, **{k: 1 for k in V49}}
WS = {'V49S': dict(B49)}
for k in V50: WS[k + ' da sola'] = {k: 1}; WS['V49S + ' + k] = {**B49, k: 1}
WS['V49S + tutte V51'] = {**B49, **{k: 1 for k in V50}}
WS['solo negativi difficili (V49+V51)'] = {k: 1 for k in V49 + V50}
WS['solo DH (V49 DH4+RL4, DH4+RH4 + V51)'] = {**{k: 1 for k in V50}, 'v49:DH4+RL4': 1, 'v49:DH4+RH4': 1}
if WRITE:
    k, c = WRITE.rsplit(':', 1); ws, c = WS[k], float(c)
    o = ok_of(dec(D, mix(MO, ws, c), shO)); print('OOF', o.sum(), 'vs V38S', o.sum() - v38.sum(), boot_ci(o, v38))
    xy = dec(DT, mix(MT, ws, c), shT)
    for i, row in enumerate(DT.itertuples()):
        tw_, th_ = map(int, PAIRS[row.pair_id]['target_size']); xy[i, 0] = np.clip(xy[i, 0], 0, tw_ - 1); xy[i, 1] = np.clip(xy[i, 1], 0, th_ - 1)
    sub_ = pd.DataFrame({'id': DT.id, 'prediction': [js.dumps([float(u), float(v_)]) for u, v_ in xy]})
    assert sub_.id.tolist() == TEST.id.tolist() and np.isfinite(xy).all() and len(sub_) == 577
    sub_.to_csv('submission_v51s.csv', index=False); print('scritto submission_v51s.csv'); sys.exit()
RES = {}
for k, ws in WS.items():
    o = ok_of(dec(D, mix(MO, ws), shO)); RES[k] = o; ref44 = RES['V49S']
    print(f'{k:28s} {o.sum()} | vs V38S {int(o.sum() - v38.sum()):+d} {boot_ci(o, v38)} | vs V49S {int(o.sum() - ref44.sum()):+d} {boot_ci(o, ref44)} | per fold vs V49S {[int(o[folds == f].sum() - ref44[folds == f].sum()) for f in range(5)]}', flush=True)
ref44 = RES['V49S']; fin = np.zeros(N, int); ch = []
for f in range(5):
    tr = folds != f; best = max(RES, key=lambda v: RES[v][tr].sum()); ch.append(best); fin[folds == f] = RES[best][folds == f]
print(f'NESTED: {fin.sum()} scelte {ch} | vs V49S ({ref44.sum()}) {int(fin.sum() - ref44.sum()):+d} CI {boot_ci(fin, ref44)}')
pickle.dump(RES, open(OUTD / 'v51_res.pkl', 'wb'))
