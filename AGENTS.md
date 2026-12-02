# Инструкции для агентов

Основной проект — `acmi-analyzer/`: разбор DCS/Tacview ACMI-треков и 6-DOF модель
ракеты AIM-120C с калибровкой по реальному пуску.

## С чего начать

1. Прочитай `acmi-analyzer/HANDOFF.md` — там текущее состояние: что восстановлено,
   параметры последней калибровки, результаты, открытые вопросы и следующие шаги.
2. `acmi-analyzer/README.md` — структура проекта и история восстановления ноутбука.

`HANDOFF.md` — единственный источник актуального состояния. Если он расходится с
README или ноутбуком, верь HANDOFF (и обнови его, если что-то изменил).

## Правила

- Python — `/workspaces/GitHub/.venv/bin/python` (pandas, numpy, scipy, matplotlib).
- Не коммить данные и артефакты: `.acmi`, `data.zip`, `*.csv`, `*.png`
  (см. `.gitignore`).
- `acmi-analyzer/src/config.json` генерируется из датамайна через
  `tools/build_config.py`; в git его нет.
- Параметры калибровки передавай в `simulate.run_simulation(...)` (`s_lift`,
  `m_delta`, `ka_scale`, `kd_scale`, `cd_scale`, `thrust_n`). Он применяет их
  **после** `load()`. Патчить `dynamics._cfg` до вызова нельзя — `load()` затрёт.
- После содержательных изменений обновляй `HANDOFF.md`: цифры, параметры,
  что сломалось и что делать дальше.

## Единицы

- В общении и отчётах — имперские: **мили** (дальность/дистанция), **узлы**
  (скорость), **футы** (высота).
- В коде, `config.json` и CSV — СИ (м, м/с, м). Не переводить внутренние
  величины, иначе сломается модель и калибровка.
- При выводе числа из СИ давать имперское значение, при необходимости СИ в
  скобках для сверки.
- Перевод: `1 м = 3.28084 фута`, `1 м/с = 1.943844 узла`,
  `1 км = 0.621371 мили`, `1 Н = 0.224809 lbf`.

## Быстрые команды

```bash
cd acmi-analyzer/src
PY=/workspaces/GitHub/.venv/bin/python

# конфиг из датамайна
$PY ../tools/build_config.py AIM_120C.lua --mach-step 0.2 -o config.json

# трек из ACMI
$PY ../tools/extract_track.py Tacview-*.txt.acmi -o track_301.csv

# сравнение с треком
$PY ../tools/compare_track.py --real track_301.csv \
    --s-lift 0.5 --m-delta 1.592 --ka-scale 0.128 --cd-scale 1.463 --thrust 24489 \
    --plot ../plots/7_cal5.png

# калибровка (5 параметров)
$PY calibrate.py
```
