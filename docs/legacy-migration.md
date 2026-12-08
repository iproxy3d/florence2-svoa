# Перенос старого датасета SVOA без повторной загрузки

**Не запускайте новый downloader до проверки путей и идентификаторов.**
Новая структура репозитория отличается расположением Python-кода, но
алгоритм `stable_name(dataset, image_id)` остался совместимым.

## Важные файлы

- `downloaded_images_v2/download_state.sqlite3`: состояние **скачивания**,
  исходные `image_id`, статусы, попытки, `local_path` и указатели обхода
  `*.next_offset`.
- `downloaded_images_v2/manifest.jsonl`: отображение исходных ID на файлы.
- `downloaded_images_v2/_cache/`, `swig_annotations/`,
  `hagrid_annotations/`: CSV и официальные аннотации.
- `svoa_work/state.sqlite3`: **другая** SQLite-база с VLM-разметкой.
  Не заменяйте ею `download_state.sqlite3`.
- `svoa_work/cache/normalized/` и `dataset.jsonl`: кэш и готовые метки
  для обучения; при переносе разметки тоже требуют согласования путей.

В предоставленном `dataset.zip` каталоги изображений пустые, файла
`download_state.sqlite3` и `manifest.jsonl` нет. Есть база с 283 строками
VLM-разметки `svoa_work/state.sqlite3`. Для восстановления тысяч ранее
скачанных файлов нужна **реальная директория на сервере**, а не этот ZIP.

Проверьте наличие файлов на сервере:

```bash
find /home/test/video_emotions/dataset -maxdepth 3 \
  \( -name download_state.sqlite3 -o -name manifest.jsonl -o -name state.sqlite3 \) -print
```

## Вариант A: оставить изображения на старом месте

Это самый безопасный путь и не требует копирования большого набора JPG.
Запустите **аудит без изменений** из корня нового репозитория:

```bash
python scripts/migrate_legacy_dataset.py \
  --from-download /home/test/video_emotions/dataset/downloaded_images_v2 \
  --to-download /home/test/video_emotions/dataset/downloaded_images_v2
```

Если `missing_registered_images`, `unidentified_images` и
`unclassified_hagrid_images` равны нулю, повторите эту же команду с
`--apply`. Она исправит абсолютные пути в SQLite и пересоздаст манифест.
Существующая база будет предварительно сохранена как `*.bak`.
После этого можно использовать существующие файлы напрямую:

```bash
python svoa.py download \
  --output-dir /home/test/video_emotions/dataset/downloaded_images_v2 \
  --limit-per-dataset 50000 \
  --archive-shuffle-block-size 0 \
  --archive-member-retries 4
```

## Вариант B: перенести в новое расположение

**Сначала аудит**, затем только по его результату `--apply`:

```bash
python scripts/migrate_legacy_dataset.py \
  --from-download /home/test/video_emotions/dataset/downloaded_images_v2 \
  --to-download ./downloaded_images_v2 \
  --method hardlink
```

В режиме `hardlink` (по умолчанию) на одном файловом разделе не
дублируется содержимое JPEG, а при невозможности создать жёсткую ссылку
используется копирование. Для независимых физических копий укажите
`--method copy`.

При `--apply` изображения, официальные аннотации, CSV-кэш и состояния
переносятся без удаления оригиналов; конфликтующие файлы не
перезаписываются. SQLite-записи сопоставляются с имеющимися JPG
по исходным идентификаторам, `local_path` меняется на новый путь,
`manifest.jsonl` генерируется заново. Получится `migration_report.json`.

### Необязательный перенос VLM-разметки

Добавьте к команде:

```text
--from-work /home/test/video_emotions/dataset/svoa_work
--to-work ./svoa_work_v2
```

Копируются `state.sqlite3`, `dataset.jsonl` и кэши VLM.
Недостающие нормализованные 768×768 JPEG при наличии оригинальных
изображений будут восстановлены **локально**, без вызова VLM API.
Если сохранить обучающие файлы невозможно, миграция блокируется.
При переносе только изображений пропустите эти два аргумента.

## Проверки и ограничения

- Аудит по умолчанию **не пишет данные**. `--apply` используется лишь
  после сверки количеств по семи источникам.
- Старые `download_state.sqlite3` и `manifest.jsonl` сохраняют точные
  исходные идентификаторы. Если их нет, восстановление из имени
  `<readable>-<12-hex>.jpg` допускается только при проверяемом совпадении
  SHA-256. Длинные усечённые имена иногда необратимы.
- Старый HaGRID без префикса класса в `image_id` нельзя корректно учитывать
  в новых квотах по классам. В этом случае миграция блокируется,
  поскольку иначе возможны повторные загрузки.
- Если данные в SQLite указывают на отсутствующие файлы или в папке есть
  хешированные файлы, не учтённые в базе, новый загрузчик **не начинает**
  скачивание молча. Сначала восстановите идентификаторы через миграцию.
- `source_status.json` описывает **последнюю попытку загрузки** и не
  заменяет SQLite.
- Старые Python-скрипты не надо копировать поверх новых.
  Не публикуйте `.env`, API-ключи, SQLite и исходные изображения в GitHub.

Для непосредственного запуска нового кода со старой директорией без
перемещения можно также передавать полный абсолютный путь в
`--output-dir` и `--download-dir` / `--work-dir` для этапа `prepare`.
