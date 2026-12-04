import sys, json, pickle
sys.argv = ['x']
exec(open('v38_robust.py').read().split("VV = [(k, c, t, r)")[0])
kit = {'G': int(G), 'box': {p: {'tbox': [int(v) for v in BOX25[p]['tbox']], 'tsize': [int(v) for v in BOX25[p]['tsize']]} for p in set(D.pair_id) | set(DT.pair_id)},
       'train': [{'id': q, 'pair_id': p, 'sh': float(s), 'fold': int(f), 'gt_pts': np.asarray(GTD[q][0], float).reshape(-1, 2).tolist(), 'gt_scale': float(GTD[q][1])} for q, p, s, f in zip(D.id, D.pair_id, shO, folds)],
       'test': [{'id': q, 'pair_id': p, 'sh': float(s), 'target_size': [int(v) for v in PAIRS[p]['target_size']]} for q, p, s in zip(DT.id, DT.pair_id, shT)]}
json.dump(kit, open('/home/claude/repro/v46s_kit.json', 'w'))
# check that my is_ok reimplementation matches ok_of on a random prediction set
xy = np.array([np.asarray(GTD[q][0], float).reshape(-1, 2)[0] + [0.08 * GTD[q][1] * (i % 3), 0] for i, q in enumerate(D.id)]); o = ok_of(xy)
mine = np.array([np.linalg.norm(np.asarray(GTD[q][0], float).reshape(-1, 2) - [x, y], axis=1).min() < 0.10 * GTD[q][1] for q, (x, y) in zip(D.id, xy)])
print('kit scritto | train', len(D), 'test', len(DT), '| ok_of == mia PCK:', bool((o.astype(bool) == mine).all()), o.sum(), mine.sum())
