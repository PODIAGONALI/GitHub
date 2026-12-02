#!/usr/bin/env python3
"""Один график: реальный пуск и две версии модели.

Модель 1 — аэродинамика и тяга из датамайна, автопилот с калибровочным усилением
           (иначе KA_SCALE=0.01 и ракета вообще не управляется).
Модель 2 — полностью калиброванные параметры (передаются флагами).
Модель 3 (флаг --c4d) — та же калибровка, но состояние и интегратор из
           библиотеки c4dynamics (src/c4d_model.py). Считается дольше: шаг 0.002 с.

Запускать из каталога src/:
  python ../tools/plot_models.py --real track_301.csv --s-lift 0.508 \
      --m-delta 1.542 --ka-scale 0.145 --cd-scale 0.563 --thrust 22175 \
      --loft-factor 3.626 --c4d --plot ../plots/12_two_models_c4d.png
"""
import argparse
import io
import pathlib
import sys
from contextlib import redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulate

CASE = dict(H0=10170.0, V0=449.0, tgt_range=151000.0, tgt_H=10668.0, tgt_vx=-355.0)


def run_case(**overrides):
    with redirect_stdout(io.StringIO()):
        simulate.run_simulation(t_max=150.0, dt=0.02, out_csv='sim_plot.csv',
                                stop_on_hit=False, **CASE, **overrides)
    return pd.read_csv('sim_plot.csv')


def run_case_c4d(**overrides):
    import c4d_model
    with redirect_stdout(io.StringIO()):
        c4d_model.run(dt=0.002, t_max=150.0, case=CASE,
                      out_csv='c4d_plot.csv', **overrides)
    return pd.read_csv('c4d_plot.csv')


def real_track(path):
    df = pd.read_csv(path)
    dt = df['t'].diff().fillna(0.0)
    vz = (df['alt'].diff() / dt.replace(0.0, np.nan)).fillna(0.0)
    v_hor = np.sqrt((df['speed'] ** 2 - vz ** 2).clip(lower=0.0))
    df['x_hor'] = (v_hor * dt).cumsum()
    return df


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def interp_curves(sim):
    """t/H/V/x из лога симуляции, приведённые к отсчётам трека."""
    return dict(t=sim['t'].values, H=sim['z'].values,
                V=sim['V'].values, x=sim['x'].values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real', required=True)
    ap.add_argument('--s-lift', type=float, default=None)
    ap.add_argument('--m-delta', type=float, default=None)
    ap.add_argument('--ka-scale', type=float, default=None)
    ap.add_argument('--cd-scale', type=float, default=None)
    ap.add_argument('--thrust', type=float, default=None)
    ap.add_argument('--loft-factor', type=float, default=None)
    ap.add_argument('--c4d', action='store_true',
                    help='добавить кривую c4dynamics (третья модель)')
    ap.add_argument('--plot', default='../plots/11_two_models.png')
    args = ap.parse_args()

    cal = dict(s_lift=args.s_lift, m_delta=args.m_delta,
               ka_scale=args.ka_scale, cd_scale=args.cd_scale,
               thrust_n=args.thrust, loft_factor=args.loft_factor)

    real = real_track(args.real)
    t = real['t'].values

    sims = [('датамайн + автопилот', run_case(ka_scale=args.ka_scale)),
            ('калибровка', run_case(**cal))]
    if args.c4d:
        sims.append(('c4dynamics', run_case_c4d(**cal)))

    curves = {}
    for name, sim in sims:
        s = interp_curves(sim)
        curves[name] = dict(
            H=np.interp(t, s['t'], s['H'], left=s['H'][0], right=s['H'][-1]),
            V=np.interp(t, s['t'], s['V'], left=s['V'][0], right=s['V'][-1]),
            x=np.interp(t, s['t'], s['x'], left=0.0, right=s['x'][-1]),
        )

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    style = {'датамайн + автопилот': ('#9aa0a6', '-.'),
             'калибровка': ('#1a73e8', '-'),
             'c4dynamics': ('#188038', '--')}

    for ax, key, ylabel, title in (
            (axes[0], 'H', 'Высота, ft', 'Высота'),
            (axes[1], 'V', 'Скорость, kn', 'Скорость'),
            (axes[2], 'x', 'Дальность, mi', 'Горизонтальная дальность')):
        scale = {'H': 3.28084, 'V': 1.943844, 'x': 1 / 1609.344}[key]
        ax.plot(t, real['alt' if key == 'H' else ('speed' if key == 'V' else 'x_hor')] * scale,
                color='#d93025', lw=2.0, label='реальный пуск (DCS)')
        for name, c in curves.items():
            c_, ls = style[name]
            ax.plot(t, c[key] * scale, color=c_, ls=ls, lw=1.6,
                    label=f'модель: {name}')
        ax.set_title(title)
        ax.set_xlabel('t, с')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    for name, c in curves.items():
        print(f'{name}: RMSE H {rmse(c["H"], real["alt"]):.0f} м, '
              f'V {rmse(c["V"], real["speed"]):.0f} м/с, '
              f'X {rmse(c["x"], real["x_hor"]):.0f} м')

    axes[0].legend(loc='upper right', fontsize=9)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=130)
    print(f'график: {args.plot}')


if __name__ == '__main__':
    main()
