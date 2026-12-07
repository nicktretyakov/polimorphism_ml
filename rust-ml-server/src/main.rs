// rust-ml-server: сетевой мост к ML-движку из rust-ml-demo.
// Фронтенд embedded в бинарник (include_str!) и раздаётся тем же сервером,
// поэтому API и страница живут на одном origin — CORS не нужен.

mod ml;

use axum::response::Html;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::net::SocketAddr;

const INDEX_HTML: &str = include_str!("../static/index.html");

// ---------- Контракты запросов ----------

#[derive(Deserialize)]
struct ModelReq {
    model_type: String,
    #[serde(default)]
    data: Vec<Vec<f64>>,
    #[serde(default)]
    labels: Vec<f64>,
    #[serde(default)]
    max_depth: Option<usize>,
    #[serde(default)]
    min_samples_split: Option<usize>,
    #[serde(default)]
    num_trees: Option<usize>,
    #[serde(default)]
    nn: Option<ml::NnConfig>,
    #[serde(default)]
    activation: Option<String>,
}

#[derive(Deserialize)]
struct OptimizeReq {
    params: Vec<f64>,
    gradients: Vec<f64>,
    lr: f64,
}

#[derive(Deserialize)]
struct MatrixReq {
    row: usize,
    #[serde(default)]
    data: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct RunMainReq {
    #[serde(default)]
    data: Vec<Vec<f64>>,
    #[serde(default)]
    labels: Vec<f64>,
    #[serde(default)]
    nn: Option<ml::NnConfig>,
}

// ---------- Валидация ----------

fn validated_data(data: &[Vec<f64>]) -> Result<(), String> {
    if data.is_empty() {
        return Err("датасет пуст: data = []".into());
    }
    let cols = data[0].len();
    if cols == 0 {
        return Err("датасет пуст: ноль признаков".into());
    }
    for (i, row) in data.iter().enumerate() {
        if row.len() != cols {
            return Err(format!(
                "строка {} имеет {} признаков, ожидалось {} — рваная матрица",
                i,
                row.len(),
                cols
            ));
        }
    }
    Ok(())
}

// Фабрика из запроса: enum ModelType -> Box<dyn Model> (как create_model в main.rs)
fn build_model(req: &ModelReq) -> Result<Box<dyn ml::Model>, String> {
    validated_data(&req.data)?;
    let model_type = match req.model_type.as_str() {
        "DecisionTree" => ml::ModelType::DecisionTree(ml::DecisionTreeParams {
            max_depth: req.max_depth.unwrap_or(3),
            min_samples_split: req.min_samples_split.unwrap_or(2).max(1),
        }),
        "NeuralNetwork" => {
            let nn = req.nn.clone().unwrap_or_default();
            ml::ModelType::NeuralNetwork(ml::NeuralNetworkParams {
                input_size: nn.input,
                hidden_size: nn.hidden,
                output_size: nn.output,
                learning_rate: nn.lr,
                optimizer_type: ml::optimizer_from_str(&nn.optimizer),
            })
        }
        "RandomForest" => ml::ModelType::RandomForest(ml::RandomForestParams {
            num_trees: req.num_trees.unwrap_or(10),
            max_depth: req.max_depth.unwrap_or(3),
            min_samples_split: req.min_samples_split.unwrap_or(2).max(1),
        }),
        other => return Err(format!("неизвестный ModelType: {other}")),
    };
    let activation = req.activation.as_deref().unwrap_or("sigmoid");
    Ok(ml::create_model(model_type, activation))
}

// ---------- Handlers ----------

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn health() -> Json<Value> {
    Json(json!({
        "ok": true,
        "service": "rust-ml-server",
        "rustc": env!("ML_RUSTC_VERSION"),
        "engine": "ML-движок портирован из rust-ml-demo/src/main.rs (rustc 1.100.1, ndarray 0.16)",
        "endpoints": [
            "POST /api/fit", "POST /api/train", "POST /api/predict",
            "POST /api/factory", "POST /api/optimize", "POST /api/matrix",
            "POST /api/run_main"
        ]
    }))
}

async fn fit(Json(req): Json<ModelReq>) -> Json<Value> {
    match build_model(&req) {
        Ok(mut model) => {
            let mut log = Vec::new();
            model.fit(&req.data, &req.labels, &mut log);
            let name = model.name().to_string();
            Json(json!({"ok": true, "model": name, "log": log}))
        }
        Err(e) => Json(json!({"ok": false, "error": e})),
    }
}

async fn train(Json(req): Json<ModelReq>) -> Json<Value> {
    match build_model(&req) {
        Ok(model) => {
            let out = model.train(&req.data);
            let fmt = format!("{out:?}");
            let name = model.name().to_string();
            let log = vec![format!("{name} Trained Output: {fmt}")];
            Json(json!({"ok": true, "model": name, "train": out, "train_fmt": fmt, "log": log}))
        }
        Err(e) => Json(json!({"ok": false, "error": e})),
    }
}

async fn predict(Json(req): Json<ModelReq>) -> Json<Value> {
    match build_model(&req) {
        Ok(model) => {
            let preds = model.predict(&req.data);
            let fmt = format!("{preds:?}");
            let name = model.name().to_string();
            let activation = req.activation.unwrap_or_else(|| "sigmoid".into());
            let log = vec![format!("{name} Predictions [{activation}]: {fmt}")];
            Json(json!({"ok": true, "model": name, "activation": activation,
                        "predictions": preds, "predictions_fmt": fmt, "log": log}))
        }
        Err(e) => Json(json!({"ok": false, "error": e})),
    }
}

async fn factory(Json(req): Json<ModelReq>) -> Json<Value> {
    match build_model(&req) {
        Ok(mut model) => {
            let mut log = Vec::new();
            model.fit(&req.data, &req.labels, &mut log);
            let name = model.name().to_string();
            log.push(format!("Trained model: {name}"));
            Json(json!({"ok": true, "model": name, "log": log}))
        }
        Err(e) => Json(json!({"ok": false, "error": e})),
    }
}

// Цикл оптимизаторов из main(): GD и Adam на одних параметрах.
// Паника бэкенда (index out of bounds при коротких gradients) — НАСТОЯЩАЯ:
// перехватывается catch_unwind и возвращается как JSON.
async fn optimize(Json(req): Json<OptimizeReq>) -> Json<Value> {
    let mut log = Vec::new();
    let mut results = Vec::new();
    let optimizers: Vec<Box<dyn ml::OptimizerTrait>> = vec![
        Box::new(ml::GradientDescentOptimizer),
        Box::new(ml::AdamOptimizer::new(0.9, 0.999, 1e-8)),
    ];
    for opt in &optimizers {
        log.push(format!("Optimizer: {}", opt.name()));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut p = req.params.clone();
            opt.optimize(&mut p, &req.gradients, req.lr);
            p
        }));
        match res {
            Ok(p) => {
                let fmt = format!("{p:?}");
                log.push(format!("Updated parameters: {fmt}"));
                results.push(json!({"name": opt.name(), "fmt": fmt, "panic": false}));
            }
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "unknown panic".into());
                log.push(format!("thread 'main' panicked: {msg}"));
                results.push(json!({"name": opt.name(), "panic": true, "message": msg}));
            }
        }
    }
    Json(json!({"ok": true, "log": log, "results": results}))
}

// process_matrix из main(): настоящая ndarray-сумма Array1<f32>
async fn matrix(Json(req): Json<MatrixReq>) -> Json<Value> {
    if let Err(e) = validated_data(&req.data) {
        return Json(json!({"ok": false, "error": e}));
    }
    let row = req.row.min(req.data.len() - 1);
    let input: Vec<f32> = req.data[row].iter().map(|&v| v as f32).collect();
    let sum = ml::process_matrix(&input);
    let log = vec![format!(
        "Direct ndarray Result: {sum}  (Array1<f32>::sum() по строке {row})"
    )];
    Json(json!({"ok": true, "sum": sum, "log": log}))
}

// Полная репликация main(): весь конвейер и все 9 видов полиморфизма
// исполняются реальным Rust-кодом внутри бинарника.
async fn run_main(Json(req): Json<RunMainReq>) -> Json<Value> {
    if let Err(e) = validated_data(&req.data) {
        return Json(json!({"ok": false, "error": e}));
    }
    let nn = req.nn.clone().unwrap_or_default();
    let mut log = Vec::new();
    let results = ml::run_main_pipeline(&req.data, &req.labels, &nn, &mut log);
    Json(json!({"ok": true, "log": log, "results": results}))
}

// ---------- Запуск ----------

#[tokio::main]
async fn main() {
    // Паники перехватываются в /api/optimize через catch_unwind;
    // хук лишь убирает дублирующий вывод в stderr.
    std::panic::set_hook(Box::new(|info| {
        eprintln!("panic перехвачен (возвращён как JSON): {info}");
    }));

    let app = Router::new()
        .route("/", get(index))
        .route("/index.html", get(index))
        .route("/api/health", get(health))
        .route("/api/fit", post(fit))
        .route("/api/train", post(train))
        .route("/api/predict", post(predict))
        .route("/api/factory", post(factory))
        .route("/api/optimize", post(optimize))
        .route("/api/matrix", post(matrix))
        .route("/api/run_main", post(run_main));

    let addr = SocketAddr::from(([0, 0, 0, 0], 3000));
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("не удалось занять порт 3000");
    println!(
        "rust-ml-server ({}) слушает http://{addr} — ML-движок живой",
        env!("ML_RUSTC_VERSION")
    );
    axum::serve(listener, app).await.unwrap();
}
