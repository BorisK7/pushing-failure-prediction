# Прогноз отказов RL-политики толкания по форме объекта

Код и данные к статье Б. А. Кузнечика «Разработка модели прогнозирования отказов RL-политики толкания по форме объекта и её применение для формирования учебного плана» (НИТУ МИСИС, 2026). Текст статьи: [BorisK7/misis-article-latex](https://github.com/BorisK7/misis-article-latex).

Цилиндрический толкатель перемещает по столу объект произвольной формы (контур модели из набора EGAD, вытянутый в призму) в заданную позу. Политика обучается PPO в MuJoCo. По её контрольным точкам собраны доли неудач на формах, которых политика не видела. На этих данных обучена модель `g(x(s), c)`: она предсказывает вероятность неудачи по геометрии формы `s` и уровню обучения политики `c` до начала толкания.

## Данные

| Файл | Содержание |
|---|---|
| `results/labels/episodes.csv.gz` | 694 320 эпизодов толкания: 3 базовые политики, по 10 контрольных точек, 1194 формы |
| `data/shapes.csv` | 2330 форм EGAD: признаки контура и разбиение `split` (обучение политики, обучение прогноза, проверка, оценочные) |
| `data/shapes.pkl` | контуры форм и их разбиение на выпуклые части (объекты `pushfail.shapes.Shape`) |
| `results/runs/*` | журналы обучения: `log.csv` (проверка каждые 250 тыс. шагов) и параметры запуска `args.json` |
| `results/predictor/` | качество моделей прогноза на проверочных формах, важность признаков, оценка надёжности меток, значимость отличий от одиночных мер (`model_comparison.csv`; нейросеть там обучена повторно, поэтому её числа немного отличаются от `test_metrics.csv`) |
| `results/predictor_s0/` | модели прогноза, которые использовались в учебных планах |
| `results/final/` | сводные таблицы и рисунки статьи |

Столбцы `episodes.csv.gz`:

| Столбец | Значение |
|---|---|
| `shape_id` | номер формы, ключ `sid` в `data/shapes.csv` |
| `episode_seed` | начальное значение генератора эпизода |
| `success` | 1, если объект доставлен с ошибкой не более 3 см и 25° |
| `pos_err`, `rot_err` | ошибка в конце эпизода, м и рад |
| `steps`, `return` | длина эпизода и сумма наград |
| `mass`, `com_x`, `com_y` | масса, кг, и смещение центра масс, м |
| `mu_floor`, `mu_pusher` | трение о стол и о толкатель |
| `run`, `timesteps`, `level` | базовая политика, контрольная точка (шаги обучения) и её уровень `c` |

## Установка

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv/Scripts/python
```

Формы уже подготовлены. Чтобы построить их заново, нужны модели [EGAD](https://dougsm.github.io/egad/) в `data/egad_train` и `data/egad_eval`.

## Порядок запуска

Параметры среды из статьи передаются через `--env`:

```bash
ENV='{"eps_pos": 0.03, "eps_rot": 0.4363, "goal_dist": [0.05, 0.12]}'

python scripts/smoke_env.py                                                    # проверка среды
python scripts/prepare_shapes.py                                               # формы (нужны модели EGAD)
python scripts/train.py --sampler uniform --seed 0 --steps 5000000 --n-envs 24 --n-procs 4 --env "$ENV"
python scripts/collect.py --stride 2 --n-test 24 --env "$ENV"                   # метки по контрольным точкам
python scripts/fit_predictors.py                                               # модели прогноза
python scripts/compare_models.py                                               # значимость отличий от одиночных мер
python scripts/train.py --sampler predictor_static --predictor results/predictor_s0/curriculum_predictors.pkl \
       --seed 0 --steps 5000000 --n-envs 24 --n-procs 4 --env "$ENV"           # учебный план
python scripts/analyze.py                                                      # таблицы и рисунки статьи
```

Варианты `--sampler`: `uniform`, `plr`, `predictor_static` (прогноз без уровня), `predictor_level` (с уровнем). Один запуск занимает 55–90 минут на четырёх ядрах CPU без видеокарты.

Случайный выбор и прогноз без уровня обучены с начальными значениями 0–39 (40 пар), прогноз с уровнем и приоритетное повторение — с 0–2.

## Устройство

- `pushfail/shapes.py` — контур 3D-модели в устойчивом положении, масштаб к 12 см, разбиение на выпуклые части, геометрические признаки. MuJoCo заменяет сетку её выпуклой оболочкой, поэтому каждая часть подключается отдельной геометрией.
- `pushfail/env.py` — среда Gymnasium со случайными массой, центром масс и трением.
- `pushfail/rollout.py` — параллельный прогон политики.
- `pushfail/predictor.py` — логистическая регрессия, градиентный бустинг, нейросеть по контуру, оценка Брайера и ECE.
- `pushfail/curriculum.py` — способы выбора форм при обучении.

## Источники

Формы получены из набора EGAD: D. Morrison, P. Corke, J. Leitner, «EGAD! An Evolved Grasping Analysis Dataset for Diversity and Reproducibility in Robotic Manipulation», IEEE RA-L, 2020. Лицензия EGAD приведена в `third_party/EGAD_LICENSE`.
