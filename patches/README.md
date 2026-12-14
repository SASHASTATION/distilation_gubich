# Локальные правки внешнего кода

`unitsa-python313-eval.patch` сохранён из прежнего рабочего Universal-Light.
Он заменяет сериализованный learning-rate schedule при загрузке checkpoint
для оценки на Python 3.13. Патч не применён к submodule автоматически.

Проверка из корня проекта:

```bash
git -C third_party/Universal-Light apply --check ../../patches/unitsa-python313-eval.patch
```

Применение после разбора адаптера teacher:

```bash
git -C third_party/Universal-Light apply ../../patches/unitsa-python313-eval.patch
```
