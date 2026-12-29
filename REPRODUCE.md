# Как воспроизвести результаты

Команды выполняются из корня проекта в PowerShell. Два окружения разделяют приложения ONNX Runtime и обучение в PyTorch. Запускайте Python с обычной проверкой утверждений, без флага `-O`.

## 1. Проверка опубликованных метрик

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiments/verify.py
.\.venv\Scripts\python.exe experiments/uncertainty.py
~~~

Первый сценарий сверяет веса, модули предсказания и три новых реестра с [файлом фиксации](results/lock.json). Он читает сохранённые выходы из [evidence](results/evidence), воспроизводит правило объединения, проверяет первые три гипотезы и статус каждого кадра. Для валидации, внутреннего теста и 500 дополнительных фотографий доступны также признаки DINOv2. По ним пересчитывается вся сетка из 24 конфигураций. Конфигурация выбирается только по валидации.

Второй сценарий обновляет [оценки неопределённости](results/uncertainty.json) для 200 новых снимков. Используется 10 000 повторов по именам авторов с начальным значением 137. В расчёте 113 имён. Два разных человека могут использовать одинаковое имя. Сохранены оценки для визуальной части, системы с OCR и их попарной разницы, а также точный критерий Мак-Немара.

В файлах `results/*.csv` с прогнозами разделитель — точка с запятой, кодировка UTF-8 с BOM. Поля `body` и `cab` относятся к двум визуальным ветвям, `focus` — к их объединению, `prediction` — к итоговому лидеру. Поле `score` показывает наибольшую оценку после softmax. Поле `tile` указывает наличие подходящего дополнительного фрагмента на этапе замеров. В итоговом правиле его вес равен нулю. Значения `ocr_group` и `ocr_score` могут присутствовать и до применения порога.

| Статус | Интерпретация |
|---|---|
| `accept` | Сработали критерии автоматического принятия |
| `review` | Две ветви расходятся без достаточного подтверждения маркировкой |
| `unknown` | Оценка ниже порога без подтверждающей надписи |
| `no_detection` | Нет надёжной маски и подтверждающей надписи |

## 2. Обучение классификаторов без исходных фотографий

Скачайте [TrainCV_features.npz](https://github.com/soebre1147/TrainCV/releases/download/v1.0.0/TrainCV_features.npz) из закрытого релиза. В архиве сохранены векторы признаков только для обучения и валидации. Для EfficientNet-B0 это массивы 5 549 × 2 × 1 904 и 711 × 2 × 1 904. Для DINOv2 — 5 549 × 384 и 711 × 384. Порядок соответствует [реестру](research/TrainCV_7000/clean.json).

~~~powershell
py -3.12 -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv-train\Scripts\python.exe experiments/retrain.py "$HOME\Downloads\TrainCV_features.npz"
~~~

Без аргумента сценарий ищет архив в `release/TrainCV_features.npz`. Он проверяет его SHA-256, создаёт отдельную папку `cache/fit-*`, обучает два линейных слоя EfficientNet-B0 и линейный и иерархический классификаторы DINOv2. Предобученные преобразователи изображений и детектор кабины на этом шаге зафиксированы. Поставляемые модели приложения сохраняются без изменений.

На контрольном запуске CPU выбрались эпохи 20 и 9 для двух ветвей EfficientNet-B0, 15 и 16 для вариантов DINOv2. Получено 693 правильных ответа из 711 для двух визуальных ветвей, 686 для линейной модели DINOv2 и 689 для иерархической. Максимальная абсолютная разница параметров с поставляемыми массивами в этой среде составила ноль. Другие версии библиотек и оборудования могут изменить численные результаты.

## 3. Проверка с оригинальными изображениями

Этот шаг требует доступа к точным файлам фотографий. Сценарий проверяет SHA-256 каждого файла перед вычислением. Второй аргумент — каталог, относительно которого указан путь в реестре. Здесь показано размещение из исходной рабочей папки с соседними каталогами `outputs` и `work`.

~~~powershell
.\.venv\Scripts\python.exe experiments/replay_photos.py val ..\outputs\TrainCV_7000\data
.\.venv\Scripts\python.exe experiments/replay_photos.py test ..\outputs\TrainCV_7000\data
.\.venv\Scripts\python.exe experiments/replay_photos.py extra ..\outputs\TrainCV_Independent500
.\.venv\Scripts\python.exe experiments/replay_photos.py fresh ..\work\final\fresh
.\.venv\Scripts\python.exe experiments/replay_photos.py unknown ..\outputs\parovoz_parser\dataset
.\.venv\Scripts\python.exe experiments/replay_photos.py coco ..\work\final\coco
~~~

Сценарий сравнивает предсказания заново загруженных моделей с CSV, не перезаписывая данные эксперимента. Для 200 новых кадров получены 185 и 189 верных ответов, 177 автоматических принятий и ноль расхождений трёх первых гипотез, визуального ответа и статуса. Небольшие расхождения вещественных оценок возможны из-за округления в CSV.

## 4. Исследовательские сценарии

В каталогах `research` и `research_support` хранятся исходные модули этапов проекта. Первые использовали структуру соседнего каталога `outputs`, вторые — `work`. Исторические сценарии зависят от локального индекса галереи, результатов ручного просмотра, кэшей и промежуточных моделей прежних версий. Они приведены для проверки методики. Для стандартного запуска используйте разделы 1–3.

| Этап | Исходный код или данные |
|---|---|
| Парсер, проверка страниц и фильтрация кандидатов | [parovoz_parser](research/parovoz_parser), [parovoz_archive](research/parovoz_archive), [расширение](research_support) |
| Проверка разбиения и близких копий | [verify_dataset.py](research/TrainCV_7000/verify_dataset.py), [сводка](research/TrainCV_7000/quality/report.json) |
| Обучение детектора кабины | [fit_cab.py](research/TrainCV_OCR/fit_cab.py), [ручная разметка](research/TrainCV_OCR/results/centers.txt) |
| Два фрагмента, признаки, обучение и экспорт | [segment.py](research/TrainCV_Focus/segment.py), [features.py](research/TrainCV_Focus/features.py), [train_focus.py](research/TrainCV_Focus/train_focus.py), [export_focus.py](research/TrainCV_Focus/export_focus.py) |
| Шесть архитектур при малом объёме данных | [probes.py](experiments/probes.py), [индексы](results/probe_split.json), файлы `results/probe_*.json` |
| DINOv2 и классификация на двух уровнях | [извлечение](experiments/extract.py), [обучение](experiments/learn.py), [результаты](results/training.json) |
| Отбор и сравнение | [измерения](experiments/measure.py), [сетка](experiments/compare.py), [контроль](experiments/lock.py) |
| Анализ фона, областей и ошибок | [карты](research/TrainCV_Focus/results/attention.json), [изменение фона](research/TrainCV_Focus/results/stress.json), [окклюзия](experiments/occlusion.py), [проекции](experiments/projection.py) |

Файлы старых стадий, включая `research/TrainCV_OCR/results/test.json`, относятся к соответствующим версиям. Метрики приложения v1.0.0 берутся из корневого [каталога results](results). При новом исследовании сохраняйте исходное правило и реестры. Выбор новой модели по дополнительным тестам потребует отдельного контрольного набора.

## 5. Сборка

Для создания EXE в PowerShell укажите первым в PATH интерпретатор с зависимостями приложения и выполните сборку.

~~~powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
$env:PATH = (Resolve-Path .venv\Scripts).Path + ";" + $env:PATH
.\build.ps1
~~~

В EXE включены веса выбранной конфигурации. Файлы DINOv2 остаются в репозитории для сравнения. Собранный файл находится в `release/TrainCV.exe`.

Проект LaTeX собирается из каталога `docs` командой `latexmk -xelatex main.tex` или `tectonic main.tex`. В Overleaf выберите XeLaTeX. В локальной проверке архив распакован в чистую папку и скомпилирован Tectonic с BibTeX. Получено 38 страниц формата A4, 23 библиографические записи, шесть рисунков и два приложения. При другой установке шрифтов разбивка на страницы может измениться.
