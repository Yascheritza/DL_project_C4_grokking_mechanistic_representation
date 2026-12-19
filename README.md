# Grokking Lab

Проект C4 воспроизводит и исследует результаты статьи Nanda et al. (ICLR 2023) «Progress Measures for Grokking via Mechanistic Interpretability».

Откройте **Grokking_Lab.ipynb** из корня проекта в VS Code или JupyterLab. Первые четыре раздела запускают небольшие эксперименты. В разделе 5 сразу доступны графики реальных длительных запусков. В разделе 6 можно пересчитать их из исходных файлов, в разделе 7 заменить компоненты. Длинное обучение по умолчанию выключено.

## Установка

Используйте Python 3.11+ и подходящую сборку PyTorch. Проверено на Python 3.12 и PyTorch 2.15.0. Если в репозитории уже есть .venv с зависимостями, достаточно выбрать её ядро. Для нового окружения из корня репозитория выполните

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m jupyter lab Grokking_Lab.ipynb
```

Пакет `grokking` находится в корне репозитория. В `saved_runs/` сохранены исходные результаты экспериментов, в `images/` — графики. Для пересчёта по весам в разделе 6 поместите `full_run_data.pth` в `large_files/`. Этот файл исключён из Git. Без него доступны готовые метрики и графики из `reference/`.

## Быстрый старт

```python
import grokking as g

r = g.modular(p=17, width=32, steps=100, random_state=42, analyze=True)
print(r.history[-1], r.analysis["key_freqs"])
r.save("runs/first.pt")
r2 = g.resume("runs/first.pt", steps=25)
g.compare({"первые 100": r, "продолжение": r2}, metric="test_acc")
```

| Вызов | Эксперимент |
|---|---|
| g.modular(operation="add", p=113) | add, subtract, x2xyy2, rand. Полный train-батч по умолчанию |
| g.addition(digits=5, size=700) | Десятичное сложение, метрики по разрядам |
| g.skip_trigram(size=None) | Поиск отмеченного токена. Для модели QK/OV передайте model_factory=g.SkipLookup |
| g.induction(size=512, batch_size=128) | Повторяющиеся подпоследовательности. В этом примере 4 шага на эпоху |
| g.sweep(g.modular, "width", [32,64], steps=10, random_state=42) | Сравнение по одному параметру с одинаковым разбиением |

В последовательностях size=None задаёт поток, целое size фиксирует выборку. Независимая тестовая выборка остаётся неизменной. Генераторы выбирают примеры с возвращением, поэтому на малых пространствах возможны совпадения. Модульная сетка разделена строго без пересечений. При мини-батчах train-метрики относятся к текущему батчу, test — ко всей фиксированной выборке. На последнем шаге в потоковом режиме измеряется следующий батч без обновления. Показатель acc усредняется по размеченным позициям. Для диагностики полной фиксированной обучающей выборки используйте g.evaluate(r.model, g.make_data(**r.config["data"]).train, r.config, {}).

**Настройки.** У всех запусков доступны steps, random_state, lr, weight_decay, warmup, width, heads, head_dim, hidden (0 отключает MLP), layers, activation, norm, device, high_precision, every, plot, output, checkpoint_every, metrics, callback и stop_loss. Явные аргументы конкретной задачи перечислены в experiments.py, общие — в experiment и fit. Для длинного запуска разумно увеличить every до 50–100. stop_loss проверяется по тестовой потере только в моменты измерения. Для независимой финальной оценки не используйте тест для остановки.

**Воспроизводимость.** Одного random_state достаточно для встроенных задач. Начальные параметры создаются на CPU. Для разбиения модульной сетки сохранён Python shuffle из статьи. Отдельные потоки задают метки, веса, train/test, эпоху перемешивания, батч и случайность шага. Временный контекст восстанавливает состояния Python, NumPy и PyTorch, в том числе при исключениях. В пользовательском коде не создавайте генератор без seed. Для независимого NumPy Generator передайте seed из grokking.randomness.stream(random_state, "train", index). Внешние библиотеки, собственные генераторы и многопоточные callbacks требуют самостоятельной синхронизации. Между версиями, устройствами и недетерминированными GPU-операциями побитовое совпадение не гарантируется.

**Сохранение.** output задаёт папку. При checkpoint_every=100 на шаге 0, через каждые 100 обновлений и в конце сохраняются компактные step_*.pt для g.load и g.checkpoints. Полный run.pt обновляется в те же моменты и поддерживает g.resume. Без checkpoint_every сохраняется только итоговый run.pt. Для каждой траектории выбирайте отдельную папку. resume принимает число дополнительных шагов. Для записи продолжения передайте output повторно. История содержит точки на границах запусков, даже если они не кратны every. Метрики и графики живут отдельно от весов. Для анализа используйте g.save_analysis, g.load_analysis и g.export. HTML работает локально. Для статических изображений нужен Kaleido.

**Расширение.** tasks.py задаёт Batch с targets формы [B] для последнего токена или [B,T] с -100 на игнорируемых позициях. Передайте g.Data и model_factory в g.experiment. Фабрика принимает именованные аргументы сети и возвращает nn.Module с логитами [B,T,V] или [B,V] для классификации. Новый способ вычисления loss меняется в engine.predictions. metrics — словарь функций (logits, labels) → число. callback(run,row) подходит для записи в W&B через уже открытый пользователем run, например callback=lambda r,row: wb.log(row,step=r.step). Пользовательские функции и данные не сериализуются, передайте их повторно. Визуализация отделена в plots.py. Для перехвата тензоров и градиентов используйте g.capture(model, *names, gradients=True), для вмешательства — model.get_submodule(name).register_forward_hook(...).

## Анализ и данные

### Два слоя и абляции

```python
run = g.modular(p=17, width=32, layers=2, steps=60, analyze=True, plot=False)
keys = run.analysis["key_freqs"]
first = g.analyze_run(run, layer=0, keys=keys, plot=False)
with g.ablate(run, layer=1, component="head", head=0):
    changed = g.analyze_run(run, keys=keys, details=False, plot=False)
print(changed["test_loss"] - run.analysis["test_loss"])
```

По умолчанию один блок. Параметр `layers` задаёт общее число блоков. В `g.modular` слой для анализа задаёт `analysis_layer`, в `g.analyze_run` и `g.checkpoints` — `layer`. Индекс 0 означает первый блок, −1 — последний (по умолчанию). Слой определяет выбор активаций и автоматический поиск частот. Restricted и Excluded 2D/3D всегда вычисляются по выходным логитам. Для модели без MLP укажите `details=False` и явные `keys`.

`g.ablate` временно пропускает блок целиком (`block`) или обнуляет вклад `attention`, `mlp` либо одной головы (`head`). При выходе из контекста вмешательство снимается. Для сопоставимости зафиксируйте частоты исходной модели. Пример для обоих блоков есть в разделе 3.1 ноутбука.

Для промежуточного MLP карта `W_L` показывает только прямой путь через остаточные связи. Для первого блока без LayerNorm доступны `W_attn` и `W_neur`. В последующих блоках или с LayerNorm график QK показывает двумерный спектр фактических оценок внимания от знака равенства к первому операнду до softmax (`score_spectrum`).

### Сохранённые результаты
- g.checkpoints(folder) фиксирует частоты последней модели для всей траектории. g.paper(path) читает исходный full_run_data.pth. В g.snapshots для старого final.pth без конфигурации явно задайте operation, fraction, random_state. Старые веса доступны для анализа, продолжение поддержано для новых полных сохранений.
- reference/progress.pt содержит все 400 точек, индивидуальные исключения 56 частот и сводку опорной модели из large_files/full_run_data.pth. reference/snapshot.pt хранит только данные для визуализации опорной модели, включая первые четыре нейрона. reference/sequences.pt содержит прореженные ряды saved_runs, около 1200–2400 точек на кривую, с исходными координатами. Читайте через g.load_analysis. Для полных рядов используйте g.saved_curves или grokking.legacy.read. Исходные веса в Git не входят.
- В figures доступны Plotly-объекты; для тихого запуска задайте plot=False, для построения без показа — g.training(r.history, show=False). Функции plots.heatmap, scatter, animate_lines поддерживают кадры. Основные режимы анализа, сравнения и экспорта показаны в ноутбуке.
