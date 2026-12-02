#!/usr/bin/env python3
"""Калибровка AIM-120C по многим пускам сразу (движок c4dynamics — основной).

Пуски берутся из скана: `cases.json` + `tracks/*.csv`
(`tools/scan_launches.py ... --export`). Cost — среднее по пускам от
(err_h + err_v + err_x), каждый вклад считается как в calibrate.py:
высота/дальность в км², скорость в (100 м/с)², прореживание — каждый 5-й
отсчёт трека. Симуляция каждого пуска идёт до конца его трека + 2 с,
`stop_on_hit=False`.

Пуски считаются в 2 процесса (по числу ядер): конфиг у движков модульный,
`run_simulation` сам делает `load()` + `apply_overrides()` на каждый вызов,
так что параллельные процессы друг другу не мешают.

Запуск из каталога src/:
  python calibrate_many.py /tmp/opencode/scan
  python calibrate_many.py /tmp/opencode/scan --only slug1 slug2
"""
import argparse
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import simulate

JOBS = []          # [(slug, case, track_path), ...]
SCRATCH = ''      # каталог для временных CSV симуляций (уст. в main до Pool)


def launch_cost(job, params):
    """Стоимость одного пуска при данных параметрах (вызывается в воркере)."""
    slug, case, track_path = job
    S_lift, M_delta, KA, Cd_scale, Thrust, Loft = params

    tr = pd.read_csv(track_path)
    t = tr['t'].to_numpy()
    z = tr['alt'].to_numpy()
    v = tr['speed'].to_numpy()

    # горизонтальная дальность трека: интеграл горизонтальной скорости
    dt = np.diff(t, prepend=0.0)
    vz = np.diff(z, prepend=0.0) / np.where(dt > 0, dt, 1e-9)
    vh = np.sqrt(np.clip(v ** 2 - vz ** 2, 0.0, None))
    x = np.cumsum(vh * dt)

    idx = np.arange(0, len(t), 5)
    if len(idx) < 2:
        idx = np.arange(0, len(t), max(1, len(t) // 20))

    out_csv = str(Path(SCRATCH) / f'calib_many_{os.getpid()}.csv')
    f = io.StringIO()
    with redirect_stdout(f):
        simulate.run_simulation(
            H0=case['H0'], V0=case['V0'], theta0_deg=case['theta0_deg'],
            tgt_range=case['tgt_range'], tgt_H=case['tgt_H'],
            tgt_vx=case['tgt_vx'], tgt_vz=case.get('tgt_vz', 0.0),
            t_max=float(t[-1]) + 2.0, dt=0.02,
            out_csv=out_csv,
            s_lift=S_lift, m_delta=M_delta,
            ka_scale=KA, kd_scale=KA, cd_scale=Cd_scale,
            thrust_n=Thrust, loft_factor=Loft,
            stop_on_hit=False)

    sim = pd.read_csv(out_csv)
    zi = np.interp(t[idx], sim['t'], sim['z'],
                   left=sim['z'].iloc[0], right=sim['z'].iloc[-1])
    vi = np.interp(t[idx], sim['t'], sim['V'],
                   left=sim['V'].iloc[0], right=sim['V'].iloc[-1])
    xi = np.interp(t[idx], sim['t'], sim['x'], left=0.0, right=sim['x'].iloc[-1])

    err_h = np.mean((zi - z[idx]) ** 2) / 1e6
    err_v = np.mean((vi - v[idx]) ** 2) / 1e4
    err_x = np.mean((xi - x[idx]) ** 2) / 1e6
    return slug, err_h + err_v + err_x


def cost_function(pool, params):
    S_lift, M_delta, KA, Cd_scale, Thrust, Loft = params
    if not (0.1 <= S_lift <= 5.0 and 0.5 <= M_delta <= 15.0
            and 0.01 <= KA <= 0.3 and 0.3 <= Cd_scale <= 1.5
            and 15000.0 <= Thrust <= 30000.0 and 1.0 <= Loft <= 6.0):
        return 1e6
    try:
        results = pool.starmap(launch_cost, [(j, params) for j in JOBS],
                               chunksize=1)
        costs = [c for _, c in results]
        cost = float(np.mean(costs))
        return cost, dict(results)
    except Exception as exc:  # noqa: BLE001 — оптимизатор не должен падать
        print(f"  [!] ошибка на {params}: {exc}")
        return 1e6, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scan_dir', type=Path)
    ap.add_argument('--only', nargs='*', default=None,
                    help='калибровать только эти slug (для отладки)')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--maxiter', type=int, default=80)
    ap.add_argument('--start', type=float, nargs=6, default=None,
                    help='стартовые 6 параметров')
    args = ap.parse_args()

    global JOBS, SCRATCH
    with open(args.scan_dir / 'cases.json') as f:
        cases = json.load(f)
    slugs = args.only if args.only else sorted(cases)
    JOBS = [(s, cases[s]['case'], args.scan_dir / 'tracks' / f'{s}.csv')
            for s in slugs
            if (args.scan_dir / 'tracks' / f'{s}.csv').exists()]
    SCRATCH = str(args.scan_dir)
    print(f'пусков в калибровке: {len(JOBS)}')

    x0 = args.start or [0.515, 1.687, 0.137, 0.548, 21985.0, 3.635]
    bounds = [(0.1, 5.0), (0.5, 15.0), (0.01, 0.3),
              (0.3, 1.5), (15000.0, 30000.0), (1.0, 6.0)]

    import multiprocessing as mp
    iteration = [0]
    t0 = time.time()

    def wrapped(params):
        iteration[0] += 1
        out = cost_function(pool, params)
        cost, per = out if isinstance(out, tuple) else (out, {})
        if iteration[0] % 5 == 0:
            print(f"  [{iteration[0]}] ({time.time()-t0:4.0f} с) "
                  f"S_lift={params[0]:.2f}, M_d={params[1]:.2f}, "
                  f"KA={params[2]:.3f}, Cd={params[3]:.3f}, "
                  f"T={params[4]/1000:.1f}кН, loft={params[5]:.2f} "
                  f"-> cost={cost:.3f}", flush=True)
        return cost

    with mp.Pool(args.workers) as pool:
        print('Старт: cost при начальных параметрах:', wrapped(x0))
        res = minimize(wrapped, x0, method='Nelder-Mead', bounds=bounds,
                       options={'maxiter': args.maxiter, 'xatol': 1e-3,
                                'fatol': 1e-3})

    print("\n=== РЕЗУЛЬТАТ (многотрековая калибровка) ===")
    print(f"S_lift   = {res.x[0]:.3f}")
    print(f"M_delta  = {res.x[1]:.3f}")
    print(f"KA_scale = {res.x[2]:.3f}")
    print(f"Cd_scale = {res.x[3]:.3f}")
    print(f"Thrust   = {res.x[4]:.0f} Н")
    print(f"Loft     = {res.x[5]:.3f}")
    print(f"Cost     = {res.fun:.4f}  (средний по {len(JOBS)} пускам)")

    with mp.Pool(args.workers) as pool:
        _, per = cost_function(pool, res.x)
    for slug in sorted(per, key=per.get, reverse=True):
        print(f"  {slug}: {per[slug]:.3f}")

    with open(args.scan_dir / 'calibration_many.json', 'w') as f:
        json.dump(dict(params=[float(p) for p in res.x],
                       cost=float(res.fun),
                       per_launch=per), f, indent=1)
    print(f"\nсохранено: {args.scan_dir}/calibration_many.json")


if __name__ == '__main__':
    main()
