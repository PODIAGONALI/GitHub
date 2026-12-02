# ACMI Analyzer

Разбор DCS/Tacview ACMI-треков и 6-DOF модель ракеты AIM-120C с калибровкой по реальным пускам.

Исходник — Google Colab `ACMI_Analyzer.ipynb` (`file_id: 1h5qhYNDu6y6OLEPek6OeppJ9Rjm8lg3Q`).
Ноутбук сохранён здесь целиком, вместе с выводами ячеек; модули из ячеек `%%writefile` вынесены в `src/`.

> **Актуальное состояние:** см. [`HANDOFF.md`](HANDOFF.md) — что восстановлено,
> параметры последней калибровки, результаты и следующие шаги. Разделы ниже —
> история восстановления ноутбука и могут отставать от текущего кода.

## Структура

```
acmi-analyzer/
├── ACMI_Analyzer.ipynb    # исходный ноутбук (с выводами прогонов)
├── HANDOFF.md             # актуальное состояние: результаты, параметры, планы
├── config.example.json    # шаблон config.json со всеми нужными ключами (значения null)
├── tools/
│   ├── build_config.py    # config.json из Lua-датамайна (Quaggles)
│   ├── extract_track.py   # трек ракеты из ACMI → CSV
│   └── compare_track.py   # прогон модели и сравнение с реальным треком
└── src/
    ├── aero.py            # аэродинамика: интерполяция таблиц Cx0/Cya/Cza/Mya/Myw
    ├── propulsion.py      # атмосфера, Мах, масса, тяга
    ├── dynamics.py        # 6-DOF: силы и моменты, S_drag vs S_lift
    ├── autopilot.py       # наведение (PN + loft) и контур управления
    ├── integrator.py      # RK4
    ├── simulate.py        # главный сценарий, пишет CSV траектории
    └── calibrate.py       # калибровка (Nelder-Mead; сейчас 5 параметров)
```

## Пайплайн

1. **Ячейки 1–2**: `gdown` качает `data.zip` (263 МБ, `FILE_ID=1b6KueKI1-npdL6Ml6VTAQFYGOE98Iirt`), распаковка → 105 файлов `.acmi`, 250.8 МБ.
2. **Ячейки 3–5**: потоковый парсер ACMI (`T=`, `Type=`, `Name=`, `Coalition=`), привязка пуска AIM-120 к цели по дистанции и времени до встречи → `launches_all.csv`, `launches_filtered.csv` (1371 пуск, 530 с H>20000 ft и R>15 nm).
3. **Ячейки 7–19**: генерация модулей модели (`%%writefile`) и их self-test'ы.
4. **Ячейка 20/22**: прогоны на 30 и 60 км, графики траекторий.
5. **Ячейка 23**: из `Tacview-20231114-223326-DCS.txt` достаётся трек ракеты `ID=301` → `track_301.csv` (932 точки, 138.6 с, Hmax 28 480 м, Vmax 1468 м/с).
6. **Ячейки 25–27**: калибровка `S_lift, M_delta, KA_scale, Cd_scale` по `track_301.csv`. Финальный результат прогона: `S_lift=1.296, M_delta=1.818, KA_scale=0.087, Cd_scale=0.957, cost=26.58`.
7. **Ячейка 28**: сравнение модели и реального трека по дальности/высоте.

## Что потеряно (нужно восстановить)

### 1. `config.json` — отсутствует полностью
Ни одна ячейка его не создаёт, но его грузят `aero.py`, `propulsion.py`, `dynamics.py`, `autopilot.py`. Без него модель не запускается.
Полный список ключей — в `config.example.json`.

Что известно из self-test'ов в выводах ноутбука:

| Ключ | Значение | Источник |
|---|---|---|
| `aero.Cx0` | `[[0, 0.468], [0.9, 0.880], [2.0, 0.420], [5.0, 0.364]]` | тест `aero.py` |
| `aero.Cya` | точка `M=2.0 → 0.506` (остальная таблица неизвестна) | тест `aero.py` |
| `mass.total_kg` | `161.48` | тест `propulsion.py` |
| `mass.fuel_kg` | `51.26` (161.48 → 110.22 после выгорания) | тест `propulsion.py` |
| `propulsion.work_time_s` | `6.5` | тест `propulsion.py` |
| `propulsion.thrust_avg_N` | `≈ 18000` (на 10 км даёт 17.6 кН) | тест `propulsion.py` |
| `geometry.S_ref_m2` | `0.0248` | лог `dynamics.py` |
| `geometry.S_FORCE_m2` | `0.5` | лог `dynamics.py` |
| `inertia.Ix/Iy/Iz`, `actuator.*`, `limits.*`, `guidance.*`, `autopilot.*`, `mass.empty_kg`, `propulsion.Isp_s`, `geometry.L_ref_m` | неизвестно | — |

### 2. `sim_final.csv` — читается, но нигде не создаётся
Ячейка 28 читает `sim_final.csv`, однако `out_csv='sim_final.csv'` нет ни в одном вызове `run_simulation`. Потеряна ячейка финального прогона с откалиброванными параметрами (вероятно, `S_lift=1.296, KA=0.087, Cd_scale=0.957`).

### 3. `Tacview-20231114-223326-DCS.txt` — внешний файл
Нужен ячейке 23 для `track_301.csv`. В ноутбук не вложен.

### 4. `data.zip` — внешний Google Drive
263 МБ, `FILE_ID=1b6KueKI1-npdL6Ml6VTAQFYGOE98Iirt`. В репозиторий не кладём (см. `.gitignore`).

### 5. Несостыковки, которые стоит знать при восстановлении
- `propulsion.py` в ноутбуке правится **отдельной ячейкой-заплаткой** (ячейка 9: `0.00002 → 0.000002` в `alt_factor`). В `src/propulsion.py` патч уже применён.
- `calibrate.py` записан дважды: ячейка 25 — версия на 3 параметра, ячейка 26 — финальная на 4. В `src/` лежит версия из ячейки 26 (она и запускалась последней).
- Ячейка 24 (`!python calibrate.py`) выполнилась **до** появления финального `calibrate.py` — порядок ячеек не совпадает с историей запусков.
- Ячейка 21 пустая.
- Ячейка 8 начинается с пустой строки перед `%%writefile` — в Colab сработало, но при выносе в `.py` магию пришлось срезать.

## Запуск

```bash
pip install -r requirements.txt
cd acmi-analyzer/src
cp ../config.example.json config.json   # и заполнить значения
python aero.py && python propulsion.py && python dynamics.py
python simulate.py H=10000 V=400 R=30000
```

CSV/ACMI/PNG с результатами в git не попадают: это данные и артефакты прогонов.
