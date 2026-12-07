# rust-ml-bridge — сетевой мост к Rust ML-бэкенду

Живой Rust-сервер на axum 0.8 + tokio: ML-движок из rust-ml-demo/src/main.rs
портирован в rust-ml-server/src/ml.rs (println! → журнал, возвращаемый фронту
как JSON). Фронтенд встроен в бинарник (include_str!) — API и страница на одном
origin, порт 3000, CORS не нужен.

## Состав
- rust-ml-server/    — рабочий крейт: src/main.rs (axum-роутер и хендлеры),
                       src/ml.rs (движок), static/index.html (fetch-фронтенд),
                       build.rs (версия rustc в /api/health), README.md (API, запуск)
- rust-ml-demo/      — оригинальный бэкенд (src/main.rs) и эталонные логи:
                       run2.log — вывод main(), с ним сверялись значения моста
- frontend/          — поставки: rust_ml_frontend_api.html (fetch-версия),
                       rust_ml_frontend.html (прежняя офлайн-версия)
- scripts/test_api.sh — curl-тесты всех 9 эндпоинтов

## Сборка и запуск (нужны cargo/rustc 1.86+)
    cd rust-ml-server
    cargo build --release
    setsid nohup target/release/rust-ml-server > server.log 2>&1 < /dev/null &

Сервер слушает 0.0.0.0:3000. Проверка: curl http://127.0.0.1:3000/api/health,
UI: http://localhost:3000 (страница отдаётся самим бинарником).

## API
GET  /             — embedded фронтенд
GET  /api/health   — статус моста + версия rustc
POST /api/fit      — fit() модели, строки println! в JSON
POST /api/train    — Train::train() → Output + {:?}-строка
POST /api/predict  — Predict::predict() → ndarray + активация
POST /api/factory  — create_model() → Box<dyn Model> + fit
POST /api/optimize — цикл GD+Adam; настоящая паника перехватывается catch_unwind
POST /api/matrix   — process_matrix: Array1<f32>::sum() (ndarray)
POST /api/run_main — полная репликация main(): конвейер + 9 видов полиморфизма,
                     включая реальные потоки Arc<Mutex<Box<dyn Model + Send>>>

Тело запроса: {"model_type":"DecisionTree|NeuralNetwork|RandomForest",
"data":[[...]],"labels":[...],"max_depth":3,"min_samples_split":2,
"nn":{"input":3,"hidden":4,"output":1,"lr":0.01,"optimizer":"Adam","activation":"sigmoid"}}

## Проверено
rustc 1.100.1; значения /api/run_main совпали с rust-ml-demo/run2.log построчно;
паника index out of bounds возвращается как JSON; preview-check: ready (порт 3000).
