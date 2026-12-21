"""Независимая проверка разложения успеха Study 2 через дверь по сохранённым paths.

Только чтение night/runs/{3072,3073,3074,lewm}/s0..5.npz. Время эпизода: 6 стадий x 25 шагов = 150 шагов.
Попадание — расстояние до цели < 16 на шагах 1..25 стадии (как в trial.simulate); после него путь пустой.
"""
import numpy as np
from pathlib import Path

runs = Path(__file__).resolve().parent.parent / 'night' / 'runs'
NAMES = ['3073', '3074', '3072', 'lewm']
RNG_SEED, B = 129001, 10000


def load(name):
    xy, steps, hits = None, [], []
    for t in range(6):
        z = np.load(runs / name / f's{t}.npz')
        xy = z['xy'] if xy is None else xy
        assert np.array_equal(z['xy'], xy)
        steps.append(z['paths'][:, :, 1:])          # (600,4,25,2), NaN после попадания
        hits.append(z['hit'])
    P = np.concatenate(steps, 2)                     # (600,4,150,2)
    return xy, P, hits[-1]


def first(mask):
    """Индекс первого True по оси шагов, 10**6 если нет."""
    return np.where(mask.any(-1), mask.argmax(-1), 10**6)


def analyse(name, rule):
    xy, P, hit = load(name)
    s, g = xy[:, 0], xy[:, 1]
    x = P[..., 0]
    d = np.linalg.norm(P - g[:, None, None], axis=-1)
    th = first(d < 16)
    assert np.array_equal(th < 10**6, hit)
    goal_left = g[:, 0] < 112
    if rule == '112':
        side = lambda v: np.where(goal_left[:, None, None], v < 112, v >= 112)
        opp = (s[:, 0] < 112) != goal_left
    else:  # строгий выход: за полосу стены 100..124
        side = lambda v: np.where(goal_left[:, None, None], v <= 100, v >= 124)
        opp = ((s[:, 0] <= 100) & (g[:, 0] >= 124)) | ((s[:, 0] >= 124) & (g[:, 0] <= 100))
    on = side(x) & ~np.isnan(x)
    tc = first(on)
    crossed = tc < 10**6
    pre = hit & (th < tc)                            # попадание без перехода раньше
    return dict(s=s, g=g, opp=opp, hit=hit, th=th, tc=tc, crossed=crossed, pre=pre, d=d, on=on)


def boot(v, rng):
    m = v[rng.integers(len(v), size=(B, len(v)))].mean(1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


def contrasts(h):
    a, b, c, d = h.astype(float).T
    return {'D-A': d - a, 'D-C': d - c, 'int': (d - c) - (b - a)}


def fmt(t):
    return f'{t[0]:+.4f} [{t[1]:+.4f},{t[2]:+.4f}]'


def main():
    out = {}
    for rule in ['112', 'strict']:
        print(f'\n===== правило перехода: {rule} =====')
        for name in NAMES:
            r = analyse(name, rule)
            out[rule, name] = r
            o = r['opp']
            hit, cr, pre = r['hit'], r['crossed'], r['pre']
            print(f'\n[{name}] задач всего 600, через дверь {o.sum()}, той же стороны {(~o).sum()}')
            for k, m in enumerate('ABCD'):
                H, C = hit[o, k], cr[o, k]
                print(f'  {m}: успех {H.sum():3d}  пересёк {C.sum():3d}  '
                      f'не пересёк {(~C).sum():3d} (из них успех {(H & ~C).sum()})  '
                      f'пересёк-не-дошёл {(C & ~H).sum():3d}  успех-до-перехода {pre[o, k].sum()}  '
                      f'| та же сторона успех {hit[~o, k].sum()}/{(~o).sum()}')
            rng = np.random.default_rng(RNG_SEED)
            # Парный бутстрап по всем 600 задачам: доля прироста успеха, объяснимая дверью,
            # = прирост «успех и пересёк» против прироста успеха.
            hs, cs, hc = contrasts(hit), contrasts(cr & o[:, None]), contrasts(hit & cr & o[:, None])
            for key in hs:
                idx = rng.integers(600, size=(B, 600))
                dh, dc = hs[key][idx].mean(1), cs[key][idx].mean(1)
                ok = np.abs(dh) > 1e-9
                ratio = cs[key].mean() / hs[key].mean() if hs[key].mean() else np.nan
                print(f'  {key:4s} успех {fmt(boot(hs[key], rng))}  переход {fmt(boot(cs[key], rng))}  '
                      f'успех&переход {fmt(boot(hc[key], rng))}  Δпереход/Δуспех {ratio:.2f}  '
                      f'P(Δпер≥Δусп/2) {np.mean(dc[ok] >= dh[ok] / 2):.2f}')
    extras(out)


def extras(out):
    print('\n===== альтернативные объяснения (правило 112, задачи через дверь) =====')
    for name in NAMES:
        r = out['112', name]
        o, hit, tc, th, cr = r['opp'], r['hit'], r['tc'], r['th'], r['crossed']
        print(f'\n[{name}]')
        for k, m in enumerate('ABCD'):
            C = cr[o, k]
            t = tc[o, k][C]
            # Успех после перехода с выровненным бюджетом: только переходы до шага 100, окно 50 шагов.
            early = C & (tc[o, k] < 100)
            win = early & (th[o, k] - tc[o, k] < 50) & hit[o, k]
            # Возвраты обратно на сторону старта после первого перехода.
            on = r['on'][o, k]
            back = np.array([(~on[i, tc[o, k][i]:])[~np.isnan(r['d'][o, k][i, tc[o, k][i]:])].any()
                             if C[i] else False for i in range(o.sum())])
            # Расстояние до цели в момент перехода.
            dd = np.array([r['d'][o, k][i, tc[o, k][i]] for i in np.flatnonzero(C)])
            strict = out['strict', name]
            print(f'  {m}: шаг перехода медиана {np.median(t) if len(t) else np.nan:5.1f}  '
                  f'успех|пересёк {(hit[o, k] & C).sum()}/{C.sum()}={(hit[o, k] & C).sum() / max(C.sum(), 1):.2f}  '
                  f'успех≤50 шагов|переход<100 {win.sum()}/{early.sum()}={win.sum() / max(early.sum(), 1):.2f}  '
                  f'вернулся назад {back.sum()}  dist при переходе медиана {np.median(dd) if len(dd) else np.nan:.0f}  '
                  f'пересёк112-но-не-строго {(cr[o, k] & ~strict["crossed"][o, k]).sum()}')
        # Где стартуют задачи, в которых D выиграл у A/C.
        win_dc = o & hit[:, 3] & ~hit[:, 2]
        lose_dc = o & ~hit[:, 3] & hit[:, 2]
        print(f'  D>C задач {win_dc.sum()}, D<C {lose_dc.sum()}; среди D>C C пересекал {cr[win_dc, 2].sum()}, '
              f'среди D<C D пересекал {cr[lose_dc, 3].sum()}')
        sd = np.abs(r['s'][:, 1] - 49)
        print(f'  |y-центр двери| старта медиана: D>C {np.median(sd[win_dc]) if win_dc.any() else np.nan:.0f}, '
              f'все через дверь {np.median(sd[o]):.0f}')


if __name__ == '__main__':
    main()
