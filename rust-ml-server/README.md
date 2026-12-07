# rust-ml-server — сетевой мост к ML-бэкенду

REST-сервер на **axum 0.8 + tokio**: ML-движок из `rust-ml-demo/src/main.rs`
портирован в `src/ml.rs` без изменения логики (`println!` → сбор строк в журнал,
который возвращается фронту как JSON). Фронтенд (`static/index.html`) встроен
в бинарник через `include_str!` — API и страница живут на одном origin, CORS не нужен.

## Сборка и запуск

```bash
export RUSTUP_HOME=/home/z/my-project/.tooling/rustup \
       CARGO_HOME=/home/z/my-project/.tooling/cargo \
       PATH=/home/z/my-project/.tooling/cargo/bin:$PATH

cd /home/z/my-project/rust-ml-server
cargo build --release
setsid nohup target/release/rust-ml-server > server.log 2>&1 < /dev/null &
```

Сервер слушает `0.0.0.0:3000` (порт превью песочницы). Проверка:
`curl http://127.0.0.1:3000/api/health`.

## API

| Метод | Путь            | Назначение                                                  |
|-------|-----------------|-------------------------------------------------------------|
| GET   | `/`             | Встроенный фронтенд (fetch-UI)                              |
| GET   | `/api/health`   | Статус моста + версия rustc, запечённая build.rs            |
| POST  | `/api/fit`      | `fit()` выбранной модели → строки `println!`                |
| POST  | `/api/train`    | `Train::train()` → Output + форматированная строка `{:?}`   |
| POST  | `/api/predict`  | `Predict::predict()` → Output (ndarray + активация)         |
| POST  | `/api/factory`  | `create_model(ModelType)` → `Box<dyn Model>` + fit          |
| POST  | `/api/optimize` | Цикл GD+Adam; паника `index out of bounds` перехватывается `catch_unwind` и возвращается как JSON |
| POST  | `/api/matrix`   | `process_matrix`: настоящая `Array1<f32>::sum()` (ndarray)  |
| POST  | `/api/run_main` | Полная репликация `main()`: весь конвейер + 9 видов полиморфизма (включая настоящие потоки, upcasting, typestate, sealed, HRTB) |

Тело запроса: `{"model_type": "DecisionTree|NeuralNetwork|RandomForest", "data": [[...]],
"labels": [...], "max_depth": 3, "min_samples_split": 2,
"nn": {"input": 3, "hidden": 4, "output": 1, "lr": 0.01, "optimizer": "Adam", "activation": "sigmoid"}}`.

## Что исполняется в бинарнике

- DecisionTree / NeuralNetwork / RandomForest на трейтах `Train`/`Predict` с
  фиксированными ассоциированными типами (супер-трейт `Model`, default-метод `fit`).
- ndarray: средние по Axis(0)/Axis(1), `Array1<f32>::sum()`.
- Оптимизаторы за `Box<dyn OptimizerTrait>`: GD и Adam (RMSprop/AdaGrad — fallback, как в оригинале).
- 9 видов полиморфизма: upcasting (Rust 1.86+), ad-hoc (Index/Display/Debug/Default/Scalar),
  APIT/RPIT, `Box<dyn Fn>`-активации, blanket-impl + `?Sized`, const generics + GATs,
  `Any` + downcasting, `Send/Sync` с реальными потоками через `Arc<Mutex<Box<dyn Model + Send>>>`,
  typestate/sealed/HRTB.

Файлы: `src/main.rs` — axum-сервер и хендлеры; `src/ml.rs` — движок; `build.rs` — версия rustc;
`static/index.html` — фронтенд.
