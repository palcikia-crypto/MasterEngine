# MasterEngine для Android

Офлайн-приложение (WebView), в которое встроен весь веб-интерфейс мастеринга
(`index.html`, `app.js`, `js-engine.js`, `engine-worker.js`) из корня репозитория.
Движок работает полностью локально на устройстве — сервер не нужен.

## Скачать и установить

Готовый APK лежит в ветке: `android/MasterEngine-debug.apk`.
Также APK собирается GitHub Actions (workflow **Build MasterEngine Android APK**)
и публикуется как артефакт каждой сборки.

1. Скачайте `MasterEngine-debug.apk` на телефон.
2. Откройте файл; разрешите установку из источника (для debug-подписи).
3. Иконка «MasterEngine» появится в списке приложений.

Минимальная версия Android: 8.0 (API 24). Загруженный трек мастерится на
устройстве, результат сохраняется кнопкой «⬇» в папку «Загрузки» (Downloads).

## Сборка из исходников

Требуется JDK 17 и Android SDK (compileSdk 35):

```bash
cd android
./gradlew assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

Веб-файлы копируются из корня репозитория gradle-задачей `syncWebAssets` —
править интерфейс нужно в корневых файлах, дубликатов нет.

## Что внутри

- `MainActivity.java` — WebView c `WebViewAssetLoader` (ассеты отдаются
  по https-виртуальному хосту, поэтому Web Worker движка работает корректно),
  выбор аудиофайла через системный file picker, скачивание результата
  в Downloads через MediaStore.
- Адаптивная иконка + заставка (splash) на базе `icon-512.png`.
- CI-сборка: `.github/workflows/android-apk.yml`.
