#!/usr/bin/env python3
"""Сканирует ACMI-матчи и собирает все пуски AIM-120C с параметрами для калибровки.

Для каждого пуска определяет:
  - трек ракеты (t, alt, speed — как extract_track);
  - цель: объект, ближайший к ракете на последних кадрах;
  - H0, V0 ракеты; апогей, Vmax, длительность;
  - дальность до цели в момент пуска, высота цели, скорость цели
    (проекция на ось пуска + вертикальная);
  - промах в последнем кадре ракеты (мал -> цель поражена);
  - исчезла ли цель сразу после ракеты (вторичный признак поражения).

Использование:
  python tools/scan_launches.py <каталог с .acmi> -o /tmp/opencode/scan
  python tools/scan_launches.py <файл.acmi> -o out_dir --select
"""
import argparse
import csv
import json
import math
import re
import zipfile
from collections import Counter, deque
from pathlib import Path

import pandas as pd

M_PER_DEG = 111320.0


def read_acmi_text(path: Path) -> str:
    with open(path, 'rb') as f:
        head = f.read(4)
    if head.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(path) as z:
            raw = z.read(z.namelist()[0])
        return raw.decode('utf-8-sig', errors='replace')
    return path.read_text(encoding='utf-8-sig', errors='replace')


def is_missile_name(name: str) -> bool:
    n = name.replace('_', '-').upper()
    return n.startswith('AIM-120')


def horiz_delta(lon1, lat1, lon2, lat2):
    dy = (lat2 - lat1) * M_PER_DEG
    dx = (lon2 - lon1) * M_PER_DEG * math.cos(math.radians((lat1 + lat2) / 2))
    return dx, dy


def dist3(lon1, lat1, a1, lon2, lat2, a2):
    dx, dy = horiz_delta(lon1, lat1, lon2, lat2)
    dz = a2 - a1
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def velocity_window(df: pd.DataFrame, k: int) -> pd.Series:
    lat = df['lat'].to_numpy()
    lon = df['lon'].to_numpy()
    alt = df['alt'].to_numpy()
    t = df['t'].to_numpy()
    n = len(df)
    out = []
    for i in range(n):
        a, b = max(0, i - k), min(n - 1, i + k)
        dt = t[b] - t[a]
        if dt <= 0:
            out.append(0.0)
            continue
        dx, dy = horiz_delta(lon[a], lat[a], lon[b], lat[b])
        dz = alt[b] - alt[a]
        out.append(math.sqrt(dx * dx + dy * dy + dz * dz) / dt)
    return pd.Series(out, index=df.index)


def _parse_T(rest, prev):
    """Разобрать T=lon|lat|alt|... с учётом пустых полей.

    DCS2ACMI не пишет неизменившиеся поля: у крейсирующей цели высота
    становится пустой (`T=4.478|4.716||...`), и строгий float() ломается.
    Пустое поле берём из предыдущей позиции (prev = (lon, lat, alt)),
    если она есть. Возвращает (lon, lat, alt) или None.
    """
    m = re.match(r'^T=([^\s,]+)', rest)
    if not m:
        return None
    v = m.group(1).split('|')
    if len(v) < 2:
        return None
    try:
        lon = float(v[0]) if v[0] else None
        lat = float(v[1]) if v[1] else None
        alt = float(v[2]) if len(v) > 2 and v[2] else None
    except ValueError:
        return None
    if lon is None and lat is None and alt is None:
        return None
    if prev is not None:
        if lon is None:
            lon = prev[0]
        if lat is None:
            lat = prev[1]
        if alt is None:
            alt = prev[2]
    elif lon is None or lat is None or alt is None:
        return None
    return lon, lat, alt


def scan_file(path: Path):
    lines = read_acmi_text(path).splitlines()

    # --- проход 1: определения объектов (Name= и/или Type=) ---
    defs = {}
    for line in lines:
        m = re.match(r'^(\d+),', line)
        if not m:
            continue
        oid = m.group(1)
        nm = re.search(r'Name=([^,\s]*)', line)
        ty = re.search(r'Type=([^,\s]*)', line)
        if nm or ty:
            defs[oid] = dict(name=(nm.group(1) if nm else ''),
                             type=(ty.group(1) if ty else ''))

    missiles = [i for i, d in defs.items()
                if d['name'] and is_missile_name(d['name'])]
    if not missiles:
        return []

    # --- проход 2: треки ракет, ближайший объект на последних кадрах ---
    pos = {}          # id -> (t, lon, lat, alt) — для поиска цели
    prev3 = {}        # id -> (lon, lat, alt) — для заполнения пустых полей
    tracks = {i: [] for i in missiles}
    tail_nearest = {i: deque(maxlen=15) for i in missiles}
    last_frame = {}          # id -> t последнего кадра
    t_now = 0.0
    file_end = 0.0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('#'):
            try:
                t_now = float(line[1:])
            except ValueError:
                pass
            file_end = max(file_end, t_now)
            continue
        parts = line.split(',', 1)
        if len(parts) < 2:
            continue
        oid, rest = parts
        p = _parse_T(rest, prev3.get(oid))
        if p is None:
            continue
        lon, lat, alt = p
        prev3[oid] = p
        pos[oid] = (t_now, lon, lat, alt)
        last_frame[oid] = t_now
        if oid in tracks:
            tracks[oid].append((t_now, lon, lat, alt))
            best = None
            for oid2, p2 in pos.items():
                if oid2 == oid or oid2 in tracks:
                    continue
                d2 = defs.get(oid2)
                if not d2 or 'Static' in d2['type'] or 'Navaid' in d2['type']:
                    continue
                d = dist3(lon, lat, alt, p2[1], p2[2], p2[3])
                if best is None or d < best[0]:
                    best = (d, oid2)
            if best:
                tail_nearest[oid].append(best)

    # --- проход 3: треки целей ---
    targets = {}
    for mid in missiles:
        if not tail_nearest[mid]:
            continue
        cnt = Counter(oid for _, oid in tail_nearest[mid])
        targets[mid] = cnt.most_common(1)[0][0]
    tgt_tracks = {tid: [] for tid in set(targets.values()) if tid}
    if tgt_tracks:
        t_now = 0.0
        tpos_prev = {}
        for line in lines:
            line = line.strip()
            if line.startswith('#'):
                try:
                    t_now = float(line[1:])
                except ValueError:
                    pass
                continue
            parts = line.split(',', 1)
            if len(parts) < 2:
                continue
            oid, rest = parts
            if oid not in tgt_tracks:
                continue
            p = _parse_T(rest, tpos_prev.get(oid))
            if p is None:
                continue
            tpos_prev[oid] = p
            tgt_tracks[oid].append((t_now, p[0], p[1], p[2]))

    # --- метрики по каждому пуску ---
    out = []
    launch_data = {}
    for mid in missiles:
        tr = tracks[mid]
        if len(tr) < 10:
            continue
        df = pd.DataFrame(tr, columns=['t', 'lon', 'lat', 'alt'])
        t0 = df['t'].iloc[0]
        df['t'] = df['t'] - t0
        med = df['t'].diff().median()
        k = max(1, int(round(0.5 / med))) if med and med > 0 else 4
        df['speed'] = velocity_window(df, k)

        rec = dict(file=path.name, missile_id=mid,
                   missile_name=defs[mid]['name'],
                   n_points=len(df), duration=round(float(df['t'].iloc[-1]), 1),
                   H0=round(float(df['alt'].iloc[0]), 1),
                   V0=round(float(df['speed'].iloc[0]), 1),
                   apogee=round(float(df['alt'].max()), 1),
                   Vmax=round(float(df['speed'].max()), 1))
        launch_data[mid] = dict(track=df, case=None)

        tid = targets.get(mid)
        if tid and tid in tgt_tracks and len(tgt_tracks[tid]) > 2:
            tt = tgt_tracks[tid]
            rec['target_id'] = tid
            rec['target_name'] = defs.get(tid, {}).get('name', '')

            # ближайший к t0 кадр цели
            best = min(tt, key=lambda p: abs(p[0] - t0))
            if abs(best[0] - t0) <= 5.0:
                # скорость цели: центральная разность на окне ±2 с вокруг t0
                win = [p for p in tt if abs(p[0] - t0) <= 2.0]
                if len(win) >= 2:
                    pa, pb = win[0], win[-1]
                    dtw = pb[0] - pa[0]
                    dx, dy = horiz_delta(pa[1], pa[2], pb[1], pb[2])
                    vx, vy = dx / dtw, dy / dtw
                    vz = (pb[3] - pa[3]) / dtw
                    # ось пуска: горизонталь, от ракеты к цели
                    ax, ay = horiz_delta(df['lon'].iloc[0], df['lat'].iloc[0],
                                         best[1], best[2])
                    norm = math.hypot(ax, ay) or 1.0
                    rec['tgt_range'] = round(dist3(
                        df['lon'].iloc[0], df['lat'].iloc[0], df['alt'].iloc[0],
                        best[1], best[2], best[3]), 1)
                    rec['tgt_H'] = round(best[3], 1)
                    rec['tgt_vx'] = round((vx * ax + vy * ay) / norm, 1)
                    rec['tgt_vz'] = round(vz, 1)
                    # начальные условия для simulate.run_simulation
                    launch_data[mid]['case'] = dict(
                        H0=rec['H0'], V0=rec['V0'], theta0_deg=0.0,
                        tgt_range=rec['tgt_range'], tgt_H=rec['tgt_H'],
                        tgt_vx=rec['tgt_vx'], tgt_vz=rec['tgt_vz'])

            # промах в конце + судьба цели
            last = tr[-1]
            tpos = min(tt, key=lambda p: abs(p[0] - last[0]))
            if abs(tpos[0] - last[0]) <= 5.0:
                rec['final_dist'] = round(dist3(last[1], last[2], last[3],
                                                tpos[1], tpos[2], tpos[3]), 1)
            tgt_last = last_frame.get(tid)
            if tgt_last is not None:
                rec['tgt_last_after'] = round(tgt_last - last[0], 1)
            rec['file_end_after'] = round(file_end - last[0], 1)
        out.append(rec)
    return out, launch_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path, help='.acmi-файл или каталог')
    ap.add_argument('-o', '--out', type=Path, default=Path('/tmp/opencode/scan'))
    ap.add_argument('--select', action='store_true',
                    help='сохранить таблицу отобранных пусков')
    ap.add_argument('--export', action='store_true',
                    help='выгрузить треки (tracks/*.csv) и cases.json для калибровки')
    ap.add_argument('--min-h0-ft', type=float, default=20000.0)
    ap.add_argument('--min-range-mi', type=float, default=18.0)
    ap.add_argument('--max-final-dist', type=float, default=1000.0,
                    help='промах в последнем кадре ракеты, м (цель рядом)')
    ap.add_argument('--max-tgt-last-after', type=float, default=3.0,
                    help='цель исчезла не позже чем через N с после ракеты')
    args = ap.parse_args()

    files = ([args.src] if args.src.is_file()
             else sorted(args.src.glob('**/*.acmi')))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.export:
        (args.out / 'tracks').mkdir(parents=True, exist_ok=True)

    rows = []
    cases = {}
    for i, f in enumerate(files, 1):
        try:
            found, launch_data = scan_file(f)
        except Exception as e:  # битый/чужой файл — не роняем весь скан
            print(f'[{i}/{len(files)}] {f.name}: ошибка {e}')
            continue
        if found:
            print(f'[{i}/{len(files)}] {f.name}: {len(found)} пусков')
        rows.extend(found)
        if args.export:
            slug_base = re.sub(r'[^\w.-]+', '_', f.stem)[:60]
            for mid, data in launch_data.items():
                if data['case'] is None:
                    continue
                slug = f'{slug_base}__{mid}'
                data['track'].to_csv(
                    args.out / 'tracks' / f'{slug}.csv',
                    columns=['t', 'alt', 'speed'], index=False)
                rec = next(r for r in found if r['missile_id'] == mid)
                cases[slug] = dict(case=data['case'], meta=rec)

    if not rows:
        print('пусков не найдено')
        return

    df = pd.DataFrame(rows)
    df.to_csv(args.out / 'launches.csv', index=False)
    if args.export and cases:
        with open(args.out / 'cases.json', 'w') as f:
            json.dump(cases, f, indent=1)
    n = len(df)
    print(f'\n всего пусков AIM-120: {n}')

    if {'tgt_range', 'final_dist', 'tgt_last_after'} <= set(df.columns):
        # поражение по сигнатуре из ACMI: явного события нет, просто ракета
        # и цель исчезают из записи, находясь рядом друг с другом
        kill = ((df.final_dist <= args.max_final_dist)
                & (df.tgt_last_after >= -0.5)
                & (df.tgt_last_after <= args.max_tgt_last_after))
        sel = df[(df.H0 >= args.min_h0_ft * 0.3048) & kill
                 & (df.tgt_range >= args.min_range_mi * 1609.344)]
        print(f' H0 >= {args.min_h0_ft:.0f} ft, поражение (промах <= '
              f'{args.max_final_dist:.0f} м, цель исчезла вместе с ракетой) '
              f'и дальность >= {args.min_range_mi:.0f} mi: {len(sel)}')
        for thr_km, thr_mi in ((18.0, 11.2), (29.0, 18.0), (33.3, 20.7)):
            cnt = len(df[(df.H0 >= args.min_h0_ft * 0.3048) & kill
                         & (df.tgt_range >= thr_km * 1000)])
            print(f'   (то же, но дальность >= {thr_km:.0f} км / {thr_mi:.1f} mi): {cnt}')
        sel.to_csv(args.out / 'selected.csv', index=False)
        print(f'\n выбрано: {len(sel)} — {args.out}/selected.csv')
        if len(sel):
            cols = ['file', 'missile_id', 'target_name', 'H0', 'V0', 'duration',
                    'apogee', 'Vmax', 'tgt_range', 'tgt_H', 'tgt_vx',
                    'final_dist']
            print(sel[[c for c in cols if c in sel.columns]].to_string(index=False))


if __name__ == '__main__':
    main()
