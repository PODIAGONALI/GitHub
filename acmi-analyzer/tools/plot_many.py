#!/usr/bin/env python3
"""Сводка по многотрековой калибровке: несколько пусков, реал против модели.

Берёт из скана (`cases.json` + `tracks/*.csv`) пуски из списка, прогоняет
модель на заданных параметрах и рисует сетку: по колонке — один пуск,
верхний ряд — высота, нижний — скорость. Плюс печатает таблицу RMSE по всем
пускам из списка.

Запускать из каталога src/:
  python ../tools/plot_many.py /tmp/opencode/scan_sel \
      --slugs-file /tmp/opencode/scan_sel/slugs_44.txt \
      --params 0.515 1.687 0.137 0.548 21985 3.635 \
      --out ../plots/13_many.png
"""
import argparse
import io
import json
import math
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulate


def track_xy(tr):
    """t, alt, speed, x (интеграл горизонтальной скорости) из трека."""
    t = tr['t'].to_numpy()
    z = tr['alt'].to_numpy()
    v = tr['speed'].to_numpy()
    dt = np.diff(t, prepend=0.0)
    vz = np.diff(z, prepend=0.0) / np.where(dt > 0, dt, 1e-9)
    vh = np.sqrt(np.clip(v ** 2 - vz ** 2, 0.0, None))
    return t, z, v, np.cumsum(vh * dt)


def run_slug(case, t_end, params, engine='c4d', scratch='.'):
    S_lift, M_delta, KA, Cd_scale, Thrust, Loft = params
    out_csv = str(Path(scratch) / f'plot_many_{time.time()}.csv')
    f = io.StringIO()
    with redirect_stdout(f):
        simulate.run_simulation(
            H0=case['H0'], V0=case['V0'], theta0_deg=case['theta0_deg'],
            tgt_range=case['tgt_range'], tgt_H=case['tgt_H'],
            tgt_vx=case['tgt_vx'], tgt_vz=case.get('tgt_vz', 0.0),
            t_max=t_end + 2.0, dt=0.02,
            out_csv=out_csv,
            s_lift=S_lift, m_delta=M_delta,
            ka_scale=KA, kd_scale=KA, cd_scale=Cd_scale,
            thrust_n=Thrust, loft_factor=Loft,
            stop_on_hit=False, engine=engine)
    df = pd.read_csv(out_csv)
    Path(out_csv).unlink(missing_ok=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scan_dir', type=Path)
    ap.add_argument('--slugs-file', type=Path, default=None)
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--params', type=float, nargs=6, required=True,
                    help='S_lift M_delta KA Cd thrust loft')
    ap.add_argument('--detail', type=int, default=4,
                    help='сколько пусков показать на графике')
    ap.add_argument('--out', default='../plots/13_many.png')
    args = ap.parse_args()

    with open(args.scan_dir / 'cases.json') as f:
        cases = json.load(f)
    if args.only:
        slugs = args.only
    elif args.slugs_file:
        slugs = args.slugs_file.read_text().split()
    else:
        slugs = sorted(cases)

    rows = []
    for slug in slugs:
        case = cases[slug]['case']
        meta = cases[slug]['meta']
        tr = pd.read_csv(args.scan_dir / 'tracks' / f'{slug}.csv')
        t, z, v, x = track_xy(tr)
        sim = run_slug(case, t[-1], args.params,
                       scratch=str(Path(args.out).resolve().parent))
        zi = np.interp(t, sim['t'], sim['z'])
        vi = np.interp(t, sim['t'], sim['V'])
        xi = np.interp(t, sim['t'], sim['x'], left=0.0)
        rows.append(dict(
            slug=slug, range_km=meta['tgt_range'] / 1000,
            dur=meta['duration'], H0_ft=meta['H0'] * 3.28084,
            apogee_real=z.max(), apogee_model=sim['z'].max(),
            x_real=x[-1], x_model=xi[-1],
            rmse_h=float(np.sqrt(np.mean((zi - z) ** 2))),
            rmse_v=float(np.sqrt(np.mean((vi - v) ** 2))),
            rmse_x=float(np.sqrt(np.mean((xi - x) ** 2))),
            _t=t, _z=z, _v=v, _x=x,
            _sim=sim))

    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(df[['slug', 'range_km', 'dur', 'rmse_h', 'rmse_v', 'rmse_x']]
          .round(1).to_string(index=False))
    print(f"\nсредний RMSE: H {df.rmse_h.mean():.0f} м, "
          f"V {df.rmse_v.mean():.0f} м/с, X {df.rmse_x.mean():.0f} м "
          f"({len(df)} пусков)")

    # детальные графики: пуски, равномерно по дальности
    order = df.sort_values('range_km').reset_index()
    picks = [order.iloc[int(i * (len(order) - 1) / max(1, args.detail - 1))]
             for i in range(args.detail)]

    fig, axes = plt.subplots(2, args.detail,
                             figsize=(4.2 * args.detail, 7.2), sharex=False)
    axes = np.atleast_2d(axes)
    for i, r in enumerate(picks):
        ax_h, ax_v = axes[0][i], axes[1][i]
        ax_h.plot(r._t, r._z, color='#d93025', lw=2, label='реал (DCS)')
        ax_h.plot(r._sim['t'], r._sim['z'], color='#1a73e8', lw=1.5,
                  ls='--', label='модель')
        ax_h.set_title(f"{r.slug[:38]}\nR0={r.range_km:.0f} км, "
                       f"t={r.dur:.0f} с, RMSE H {r.rmse_h:.0f} м",
                       fontsize=9)
        ax_h.set_ylabel('H, м')
        ax_h.grid(alpha=0.3)
        ax_h.legend(fontsize=8)
        ax_v.plot(r._t, r._v, color='#d93025', lw=2)
        ax_v.plot(r._sim['t'], r._sim['V'], color='#1a73e8', lw=1.5, ls='--')
        ax_v.set_xlabel('t, с')
        ax_v.set_ylabel('V, м/с')
        ax_v.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f'график: {args.out}')


if __name__ == '__main__':
    main()
