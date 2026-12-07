// ML-движок rust-ml-demo, портированный в сервер без изменений логики:
// единственная адаптация — println! заменён на сбор строк в журнал (Log),
// который REST-эндпоинты возвращают фронтенду как JSON.

use ndarray::{Array1, Array2, Axis};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Deref, Div, Index};
use std::sync::{Arc, Mutex};

pub type Log = Vec<String>;

// ---------- Трейты (как в main.rs; fit получает журнал) ----------

pub trait Train {
    type Output;
    type Input;
    fn train(&self, data: &Self::Input) -> Self::Output;
}

pub trait Predict {
    type Input;
    type Output;
    fn predict(&self, data: &Self::Input) -> Self::Output;
}

// 1. Иерархия трейтов: Model — СУПЕР-ТРЕЙТ (наследует Train и Predict),
//    метод по умолчанию fit, upcasting стабилен с Rust 1.86.
pub trait Model:
    Train<Input = Vec<Vec<f64>>, Output = Vec<f64>>
    + Predict<Input = Vec<Vec<f64>>, Output = Vec<f64>>
{
    fn name(&self) -> &str;

    fn fit(&mut self, data: &Vec<Vec<f64>>, labels: &[f64], log: &mut Log) {
        log.push(format!(
            "[{}] fit по умолчанию из трейта Model: {} образцов, {} меток (переиспользуемая логика)",
            self.name(),
            data.len(),
            labels.len()
        ));
    }

    // 7. Рефлексия: Any + downcasting
    fn as_any(&self) -> &dyn Any;
}

// ---------- Оптимизаторы ----------

pub enum OptimizerType {
    GradientDescent,
    Adam,
    RMSprop,
    AdaGrad,
}

pub fn optimizer_from_str(s: &str) -> OptimizerType {
    match s {
        "Adam" => OptimizerType::Adam,
        "RMSprop" => OptimizerType::RMSprop,
        "AdaGrad" => OptimizerType::AdaGrad,
        _ => OptimizerType::GradientDescent,
    }
}

pub trait OptimizerTrait {
    fn name(&self) -> &str;
    fn optimize(&self, params: &mut Vec<f64>, gradients: &Vec<f64>, learning_rate: f64);
}

pub struct GradientDescentOptimizer;

impl OptimizerTrait for GradientDescentOptimizer {
    fn name(&self) -> &str {
        "Gradient Descent"
    }

    fn optimize(&self, params: &mut Vec<f64>, gradients: &Vec<f64>, learning_rate: f64) {
        for i in 0..params.len() {
            params[i] -= learning_rate * gradients[i];
        }
    }
}

pub struct AdamOptimizer {
    beta1: f64,
    beta2: f64,
    epsilon: f64,
}

impl AdamOptimizer {
    pub fn new(beta1: f64, beta2: f64, epsilon: f64) -> Self {
        AdamOptimizer { beta1, beta2, epsilon }
    }
}

impl OptimizerTrait for AdamOptimizer {
    fn name(&self) -> &str {
        "Adam"
    }

    fn optimize(&self, params: &mut Vec<f64>, gradients: &Vec<f64>, learning_rate: f64) {
        // Simplified Adam implementation
        for i in 0..params.len() {
            params[i] -=
                learning_rate * gradients[i] / (self.epsilon + gradients[i].abs());
        }
    }
}

// ---------- Конфиг NN из HTTP-запроса ----------

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NnConfig {
    pub input: usize,
    pub hidden: usize,
    pub output: usize,
    pub lr: f64,
    pub optimizer: String,
    pub activation: String,
}

impl Default for NnConfig {
    fn default() -> Self {
        NnConfig {
            input: 3,
            hidden: 4,
            output: 1,
            lr: 0.01,
            optimizer: "Adam".into(),
            activation: "sigmoid".into(),
        }
    }
}

pub type Activation = Box<dyn Fn(f64) -> f64 + Send>;

pub fn activation_box(name: &str) -> Activation {
    match name {
        "relu" => Box::new(make_relu()),
        _ => Box::new(make_sigmoid()),
    }
}

// ---------- Параметры моделей и фабрика ----------

pub enum ModelType {
    DecisionTree(DecisionTreeParams),
    NeuralNetwork(NeuralNetworkParams),
    RandomForest(RandomForestParams),
}

pub struct DecisionTreeParams {
    pub max_depth: usize,
    pub min_samples_split: usize,
}

pub struct NeuralNetworkParams {
    pub input_size: usize,
    pub hidden_size: usize,
    pub output_size: usize,
    pub learning_rate: f64,
    pub optimizer_type: OptimizerType,
}

pub struct RandomForestParams {
    pub num_trees: usize,
    pub max_depth: usize,
    pub min_samples_split: usize,
}

pub fn create_model(model_type: ModelType, activation: &str) -> Box<dyn Model> {
    match model_type {
        ModelType::DecisionTree(params) => Box::new(DecisionTree::new(
            params.max_depth,
            params.min_samples_split,
        )),
        ModelType::NeuralNetwork(params) => Box::new(NeuralNetwork::new(
            params.input_size,
            params.hidden_size,
            params.output_size,
            params.learning_rate,
            params.optimizer_type,
            activation_box(activation),
        )),
        ModelType::RandomForest(params) => Box::new(RandomForest::new(
            params.num_trees,
            params.max_depth,
            params.min_samples_split,
        )),
    }
}

// ---------- Датасет и обёртки ----------

pub struct SimpleDataset {
    pub data: Vec<Vec<f64>>,
    pub labels: Vec<f64>,
}

// 2. Ad-hoc: перегрузка оператора индексации
impl Index<usize> for SimpleDataset {
    type Output = Vec<f64>;

    fn index(&self, i: usize) -> &Self::Output {
        &self.data[i]
    }
}

pub struct DatasetWrapper<D>(D);

impl<D> DatasetWrapper<D> {
    pub fn new(dataset: D) -> Self {
        DatasetWrapper(dataset)
    }
}

impl<D> Deref for DatasetWrapper<D> {
    type Target = D;

    fn deref(&self) -> &D {
        &self.0
    }
}

// ---------- DecisionTree ----------

#[derive(Debug)]
pub struct DecisionTree {
    pub max_depth: usize,
    pub min_samples_split: usize,
}

impl DecisionTree {
    pub fn new(max_depth: usize, min_samples_split: usize) -> Self {
        DecisionTree { max_depth, min_samples_split }
    }

    // Инхерентный fit (трейтовый переопределённый метод делегирует сюда)
    fn fit(&mut self, data: &Vec<Vec<f64>>, _labels: &[f64], log: &mut Log) {
        log.push(format!(
            "Training DecisionTree with max_depth={}, min_samples_split={}",
            self.max_depth, self.min_samples_split
        ));
        log.push(format!(
            "Training on {} samples with {} features",
            data.len(),
            data[0].len()
        ));
    }
}

impl Model for DecisionTree {
    fn name(&self) -> &str {
        "Decision Tree"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn fit(&mut self, data: &Vec<Vec<f64>>, labels: &[f64], log: &mut Log) {
        // Вызов self.fit(...) выбирает ИНХЕРЕНТНЫЙ метод, не трейтовый
        self.fit(data, labels, log);
    }
}

// ---------- ModelWrapper (Deref-полиморфизм) ----------

pub struct ModelWrapper<M>(M);

impl<M> ModelWrapper<M> {
    pub fn new(model: M) -> Self {
        ModelWrapper(model)
    }
}

impl<M> Deref for ModelWrapper<M> {
    type Target = M;

    fn deref(&self) -> &M {
        &self.0
    }
}

impl<M> Train for ModelWrapper<M>
where
    M: Train,
{
    type Output = M::Output;
    type Input = M::Input;

    fn train(&self, data: &Self::Input) -> Self::Output {
        self.0.train(data)
    }
}

impl<M> Predict for ModelWrapper<M>
where
    M: Predict,
{
    type Input = M::Input;
    type Output = M::Output;

    fn predict(&self, data: &Self::Input) -> Self::Output {
        self.0.predict(data)
    }
}

// Train для DecisionTree: среднее по каждому признаку
impl Train for DecisionTree {
    type Output = Vec<f64>;
    type Input = Vec<Vec<f64>>;

    fn train(&self, data: &Self::Input) -> Self::Output {
        if data.is_empty() || data[0].is_empty() {
            return Vec::new();
        }

        let num_features = data[0].len();
        let mut result = vec![0.0; num_features];

        for feature_idx in 0..num_features {
            let sum: f64 = data.iter().map(|sample| sample[feature_idx]).sum();
            result[feature_idx] = sum / data.len() as f64;
        }

        result
    }
}

// Predict для DecisionTree: среднее по каждому образцу
impl Predict for DecisionTree {
    type Input = Vec<Vec<f64>>;
    type Output = Vec<f64>;

    fn predict(&self, data: &Self::Input) -> Self::Output {
        data.iter()
            .map(|sample| sample.iter().sum::<f64>() / sample.len() as f64)
            .collect()
    }
}

// ---------- NeuralNetwork ----------

struct NeuralNetwork {
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
    learning_rate: f64,
    optimizer: Box<dyn OptimizerTrait + Send>,
    activation: Activation,
}

impl NeuralNetwork {
    fn new(
        input_size: usize,
        hidden_size: usize,
        output_size: usize,
        learning_rate: f64,
        optimizer_type: OptimizerType,
        activation: Activation,
    ) -> Self {
        let optimizer: Box<dyn OptimizerTrait + Send> = match optimizer_type {
            OptimizerType::GradientDescent => Box::new(GradientDescentOptimizer),
            OptimizerType::Adam => Box::new(AdamOptimizer::new(0.9, 0.999, 1e-8)),
            _ => Box::new(GradientDescentOptimizer), // Default to Gradient Descent
        };

        NeuralNetwork {
            input_size,
            hidden_size,
            output_size,
            learning_rate,
            optimizer,
            activation,
        }
    }

    fn fit(&mut self, data: &Vec<Vec<f64>>, _labels: &[f64], log: &mut Log) {
        log.push(format!(
            "Training Neural Network with {} input features, {} hidden neurons, and {} output neurons",
            self.input_size, self.hidden_size, self.output_size
        ));
        log.push(format!(
            "Using {} optimizer with learning rate {}",
            self.optimizer.name(),
            self.learning_rate
        ));
        log.push(format!("Training on {} samples", data.len()));

        let mut params = vec![0.0; 10]; // Example parameters
        let gradients = vec![0.1; 10]; // Example gradients

        self.optimizer
            .optimize(&mut params, &gradients, self.learning_rate);
    }
}

impl Model for NeuralNetwork {
    fn name(&self) -> &str {
        "Neural Network"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn fit(&mut self, data: &Vec<Vec<f64>>, labels: &[f64], log: &mut Log) {
        self.fit(data, labels, log);
    }
}

// Train для NN: ndarray, среднее по оси 0
impl Train for NeuralNetwork {
    type Output = Vec<f64>;
    type Input = Vec<Vec<f64>>;

    fn train(&self, data: &Self::Input) -> Self::Output {
        if data.is_empty() || data[0].is_empty() {
            return Vec::new();
        }

        let rows = data.len();
        let cols = data[0].len();
        let mut array_data = Array2::zeros((rows, cols));

        for (i, row) in data.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                array_data[[i, j]] = val;
            }
        }

        let mean = array_data.mean_axis(Axis(0)).unwrap();
        mean.to_vec()
    }
}

// Predict для NN: ndarray, среднее по оси 1 + замыкание-активация (демо №4)
impl Predict for NeuralNetwork {
    type Input = Vec<Vec<f64>>;
    type Output = Vec<f64>;

    fn predict(&self, data: &Self::Input) -> Self::Output {
        if data.is_empty() {
            return Vec::new();
        }

        let rows = data.len();
        let cols = data[0].len();
        let mut array_data = Array2::zeros((rows, cols));

        for (i, row) in data.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                array_data[[i, j]] = val;
            }
        }

        let mean = array_data.mean_axis(Axis(1)).unwrap();
        mean.iter().map(|&x| (self.activation)(x)).collect()
    }
}

// ---------- RandomForest ----------

#[derive(Debug)]
pub struct RandomForest {
    pub num_trees: usize,
    pub max_depth: usize,
    pub min_samples_split: usize,
}

impl RandomForest {
    pub fn new(num_trees: usize, max_depth: usize, min_samples_split: usize) -> Self {
        RandomForest { num_trees, max_depth, min_samples_split }
    }
}

// fit НЕ переопределяется — сработает метод по умолчанию из Model
impl Model for RandomForest {
    fn name(&self) -> &str {
        "Random Forest"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Train for RandomForest {
    type Output = Vec<f64>;
    type Input = Vec<Vec<f64>>;

    fn train(&self, data: &Self::Input) -> Self::Output {
        if data.is_empty() || data[0].is_empty() {
            return Vec::new();
        }

        let num_features = data[0].len();
        let mut result = vec![0.0; num_features];

        for feature_idx in 0..num_features {
            let sum: f64 = data.iter().map(|sample| sample[feature_idx]).sum();
            result[feature_idx] = sum / data.len() as f64;
        }

        result
    }
}

impl Predict for RandomForest {
    type Input = Vec<Vec<f64>>;
    type Output = Vec<f64>;

    fn predict(&self, data: &Self::Input) -> Self::Output {
        data.iter()
            .map(|sample| sample.iter().sum::<f64>() / sample.len() as f64)
            .collect()
    }
}

// ---------- 2. Ad-hoc: Display / Debug / Default ----------

impl fmt::Display for DecisionTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DecisionTree(max_depth={}, min_samples_split={})",
            self.max_depth, self.min_samples_split
        )
    }
}

impl fmt::Display for NeuralNetwork {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NeuralNetwork(in={}, hidden={}, out={}, lr={}, optimizer={})",
            self.input_size,
            self.hidden_size,
            self.output_size,
            self.learning_rate,
            self.optimizer.name()
        )
    }
}

impl fmt::Display for RandomForest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RandomForest(trees={}, max_depth={}, min_samples_split={})",
            self.num_trees, self.max_depth, self.min_samples_split
        )
    }
}

impl fmt::Debug for NeuralNetwork {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NeuralNetwork")
            .field("input_size", &self.input_size)
            .field("hidden_size", &self.hidden_size)
            .field("output_size", &self.output_size)
            .field("learning_rate", &self.learning_rate)
            .field("optimizer", &self.optimizer.name())
            .finish()
    }
}

impl Default for DecisionTree {
    fn default() -> Self {
        DecisionTree::new(5, 2)
    }
}

// ---------- 2. Ad-hoc: числовая абстракция Scalar ----------

trait Scalar: Copy + PartialOrd + Add<Output = Self> + Div<Output = Self> + From<u16> {}
impl Scalar for f64 {}
impl Scalar for f32 {}

fn scalar_mean<S: Scalar>(xs: &[S]) -> S {
    let mut acc = S::from(0u16);
    for &x in xs {
        acc = acc + x;
    }
    acc / S::from(xs.len() as u16)
}

// ---------- 3. impl Trait: APIT и RPIT ----------

fn train_model_apit(
    model: &impl Train<Input = Vec<Vec<f64>>, Output = Vec<f64>>,
    data: &Vec<Vec<f64>>,
) -> Vec<f64> {
    model.train(data)
}

fn make_adam() -> impl OptimizerTrait {
    AdamOptimizer::new(0.9, 0.999, 1e-8)
}

fn make_sigmoid() -> impl Fn(f64) -> f64 {
    |x| 1.0 / (1.0 + (-x).exp())
}

fn make_relu() -> impl Fn(f64) -> f64 {
    |x| if x > 0.0 { x } else { 0.0 }
}

// ---------- 5. Blanket-реализации и ?Sized ----------

impl<T: Train + ?Sized> Train for &T {
    type Output = T::Output;
    type Input = T::Input;

    fn train(&self, data: &Self::Input) -> Self::Output {
        // Только UFCS: обычный вызов снова попал бы в этот же blanket-impl
        T::train(*self, data)
    }
}

fn train_via_ref<T>(model: T, data: &<T as Train>::Input) -> <T as Train>::Output
where
    T: Train,
{
    model.train(data)
}

fn describe<M>(model: &M, log: &mut Log)
where
    M: Model + ?Sized,
{
    log.push(format!(
        "describe<M: Model + ?Sized> — работаю с {}",
        model.name()
    ));
}

// ---------- 6. Const generics ----------

struct Layer<const IN: usize, const OUT: usize> {
    weights: [[f64; OUT]; IN],
}

impl<const IN: usize, const OUT: usize> Layer<IN, OUT> {
    fn filled(value: f64) -> Self {
        Layer { weights: [[value; OUT]; IN] }
    }
}

impl<const IN: usize, const OUT: usize> Predict for Layer<IN, OUT> {
    type Input = [f64; IN];
    type Output = [f64; OUT];

    fn predict(&self, data: &Self::Input) -> Self::Output {
        let mut out = [0.0; OUT];
        for o in 0..OUT {
            let mut s = 0.0;
            for i in 0..IN {
                s += self.weights[i][o] * data[i];
            }
            out[o] = s;
        }
        out
    }
}

// ---------- 6. GAT ----------

trait Batch {
    type View<'a>
    where
        Self: 'a;
    fn batch(&self) -> Self::View<'_>;
}

impl Batch for SimpleDataset {
    type View<'a> = &'a [Vec<f64>];

    fn batch(&self) -> Self::View<'_> {
        &self.data
    }
}

impl<D: Batch> Batch for DatasetWrapper<D> {
    type View<'a> = D::View<'a>
    where
        D: 'a;

    fn batch(&self) -> Self::View<'_> {
        self.0.batch()
    }
}

// ---------- 8. Send/Sync (компиляционные проверки) ----------

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}

// ---------- 9a. Typestate ----------

struct Untrained;
struct Trained;

struct TypedModel<S> {
    inner: DecisionTree,
    _state: PhantomData<S>,
}

impl TypedModel<Untrained> {
    fn new(max_depth: usize, min_samples_split: usize) -> Self {
        TypedModel {
            inner: DecisionTree::new(max_depth, min_samples_split),
            _state: PhantomData,
        }
    }

    fn fit(mut self, data: &Vec<Vec<f64>>, labels: &[f64], log: &mut Log) -> TypedModel<Trained> {
        self.inner.fit(data, labels, log);
        TypedModel { inner: self.inner, _state: PhantomData }
    }
}

impl TypedModel<Trained> {
    fn predict(&self, data: &Vec<Vec<f64>>) -> Vec<f64> {
        self.inner.predict(data)
    }
}

// ---------- 9b. Sealed trait ----------

mod sealed {
    pub trait Sealed {}
}

trait SealedOptimizer: sealed::Sealed {
    fn describe(&self) -> &str;
}

impl sealed::Sealed for GradientDescentOptimizer {}
impl sealed::Sealed for AdamOptimizer {}

impl SealedOptimizer for GradientDescentOptimizer {
    fn describe(&self) -> &str {
        "Gradient Descent (sealed-иерархия)"
    }
}

impl SealedOptimizer for AdamOptimizer {
    fn describe(&self) -> &str {
        "Adam (sealed-иерархия)"
    }
}

fn describe_optimizer(optimizer: &impl SealedOptimizer, log: &mut Log) {
    log.push(format!("sealed: {}", optimizer.describe()));
}

// ---------- 9c. HRTB ----------

fn row_stats<F>(data: &Vec<Vec<f64>>, f: F) -> Vec<f64>
where
    F: for<'a> Fn(&'a [f64]) -> f64,
{
    data.iter().map(|row| f(row)).collect()
}

// ---------- Общие функции ----------

fn train_model<T>(model: &mut T, data: &T::Input, labels: &[f64], log: &mut Log)
where
    T: Train,
{
    let _ = model.train(data);
    log.push(format!("Model trained with {} labels", labels.len()));
}

fn make_predictions<P>(model: &P, data: &P::Input) -> P::Output
where
    P: Predict,
{
    model.predict(data)
}

pub fn process_matrix(input: &[f32]) -> f32 {
    let array = Array1::from_vec(input.to_vec());
    array.sum()
}

fn train_any_model<M>(model: &ModelWrapper<M>, data: &Vec<Vec<f64>>, labels: &[f64], log: &mut Log)
where
    M: Train<Input = Vec<Vec<f64>>, Output = Vec<f64>>,
{
    let _ = model.train(data);
    log.push(format!("Model trained with {} labels through Deref", labels.len()));
}

fn train_model_with_coercion(model: &dyn Model, data: &Vec<Vec<f64>>, labels: &[f64], log: &mut Log) {
    log.push(format!(
        "Training {} model with {} samples and {} labels",
        model.name(),
        data.len(),
        labels.len()
    ));
}

fn train_model_with_mutable_coercion(
    model: &mut dyn Model,
    data: &Vec<Vec<f64>>,
    labels: &[f64],
    log: &mut Log,
) {
    log.push(format!(
        "Training {} model with {} samples and {} labels",
        model.name(),
        data.len(),
        labels.len()
    ));
    model.fit(data, labels, log);
}

// ---------- Полная репликация main() ----------

pub fn run_main_pipeline(
    data: &Vec<Vec<f64>>,
    labels: &Vec<f64>,
    nn_cfg: &NnConfig,
    log: &mut Log,
) -> serde_json::Value {
    let dataset = SimpleDataset { data: data.clone(), labels: labels.clone() };
    let dataset_wrapper = DatasetWrapper::new(dataset);

    // --- оригинальный поток main() ---
    let mut tree = DecisionTree::new(3, 2);
    tree.fit(&dataset_wrapper.data, &dataset_wrapper.labels, log);
    train_model(&mut tree, &dataset_wrapper.data, &dataset_wrapper.labels, log);

    let predictions = make_predictions(&tree, &dataset_wrapper.data);
    log.push(format!("Decision Tree Predictions: {:?}", predictions));

    let trained_output = tree.train(&dataset_wrapper.data);
    log.push(format!("Decision Tree Trained Output: {:?}", trained_output));

    let mut nn_model = NeuralNetwork::new(
        nn_cfg.input,
        nn_cfg.hidden,
        nn_cfg.output,
        nn_cfg.lr,
        optimizer_from_str(&nn_cfg.optimizer),
        activation_box(&nn_cfg.activation),
    );
    nn_model.fit(&dataset_wrapper.data, &dataset_wrapper.labels, log);

    let nn_predictions = make_predictions(&nn_model, &dataset_wrapper.data);
    log.push(format!("Neural Network Predictions: {:?}", nn_predictions));

    let input = [1.0_f32, 2.0, 3.0];
    let matrix_result = process_matrix(&input);
    log.push(format!("Direct ndarray Result: {}", matrix_result));

    // --- Deref-полиморфизм ---
    let tree_wrapper = ModelWrapper::new(DecisionTree::new(5, 3));
    let nn_wrapper = ModelWrapper::new(NeuralNetwork::new(
        3,
        4,
        1,
        0.01,
        OptimizerType::GradientDescent,
        Box::new(make_sigmoid()),
    ));

    train_any_model(&tree_wrapper, &dataset_wrapper.data, &dataset_wrapper.labels, log);
    train_any_model(&nn_wrapper, &dataset_wrapper.data, &dataset_wrapper.labels, log);

    let wrapped_predictions = make_predictions(&tree_wrapper, &dataset_wrapper.data);
    log.push(format!("Wrapped Decision Tree Predictions: {:?}", wrapped_predictions));

    // --- coercion-полиморфизм ---
    let tree_ref: &DecisionTree = &tree;
    let nn_ref: &NeuralNetwork = &nn_model;
    train_model_with_coercion(tree_ref, &dataset_wrapper.data, &dataset_wrapper.labels, log);
    train_model_with_coercion(nn_ref, &dataset_wrapper.data, &dataset_wrapper.labels, log);

    let tree_mut_ref: &mut DecisionTree = &mut tree;
    let nn_mut_ref: &mut NeuralNetwork = &mut nn_model;
    train_model_with_mutable_coercion(tree_mut_ref, &dataset_wrapper.data, &dataset_wrapper.labels, log);
    train_model_with_mutable_coercion(nn_mut_ref, &dataset_wrapper.data, &dataset_wrapper.labels, log);

    let models: Vec<&dyn Model> = vec![&tree, &nn_model];
    for model in models {
        log.push(format!("Model name: {}", model.name()));
    }

    // --- цикл оптимизаторов (фиксированные значения main()) ---
    let optimizers: Vec<Box<dyn OptimizerTrait>> = vec![
        Box::new(GradientDescentOptimizer),
        Box::new(AdamOptimizer::new(0.9, 0.999, 1e-8)),
    ];
    let mut optimizer_results = Vec::new();
    for optimizer in &optimizers {
        log.push(format!("Optimizer: {}", optimizer.name()));
        let mut params = vec![1.0, 2.0, 3.0];
        let gradients = vec![0.1, 0.2, 0.3];
        optimizer.optimize(&mut params, &gradients, 0.01);
        log.push(format!("Updated parameters: {:?}", params));
        optimizer_results.push(format!("{params:?}"));
    }

    // --- фабрика (create_model) ---
    let model_types = vec![
        ModelType::DecisionTree(DecisionTreeParams { max_depth: 5, min_samples_split: 2 }),
        ModelType::NeuralNetwork(NeuralNetworkParams {
            input_size: nn_cfg.input,
            hidden_size: nn_cfg.hidden,
            output_size: nn_cfg.output,
            learning_rate: nn_cfg.lr,
            optimizer_type: optimizer_from_str(&nn_cfg.optimizer),
        }),
        ModelType::RandomForest(RandomForestParams { num_trees: 10, max_depth: 4, min_samples_split: 3 }),
    ];
    let mut factory_names = Vec::new();
    for model_type in model_types {
        let mut model = create_model(model_type, "sigmoid");
        model.fit(&dataset_wrapper.data, &dataset_wrapper.labels, log);
        log.push(format!("Trained model: {}", model.name()));
        factory_names.push(model.name().to_string());
    }

    // === 1. Иерархия трейтов ===
    log.push(String::new());
    log.push("=== 1. Иерархия трейтов: Model: Train + Predict ===".into());

    let model_dyn: &dyn Model = &tree;
    let _ = model_dyn.train(&dataset_wrapper.data);
    log.push("dyn Model вызвал унаследованный train()".into());

    // UPCASTING (стабильно с Rust 1.86)
    let as_train: &dyn Train<Input = Vec<Vec<f64>>, Output = Vec<f64>> = model_dyn;
    let upcast_train = as_train.train(&dataset_wrapper.data);
    log.push(format!("upcast &dyn Model -> &dyn Train: {:?}", upcast_train));

    let as_predict: &dyn Predict<Input = Vec<Vec<f64>>, Output = Vec<f64>> = model_dyn;
    let upcast_predict = as_predict.predict(&dataset_wrapper.data);
    log.push(format!("upcast &dyn Model -> &dyn Predict: {:?}", upcast_predict));

    let mut rf = RandomForest::new(4, 3, 2);
    let rf_dyn: &mut dyn Model = &mut rf;
    rf_dyn.fit(&dataset_wrapper.data, &dataset_wrapper.labels, log);

    // === 2. Ad-hoc ===
    log.push(String::new());
    log.push("=== 2. Ad-hoc: Index, Display/Debug/Default, generic-числа ===".into());

    log.push(format!("dataset_wrapper[0] = {:?}", dataset_wrapper[0]));
    log.push(format!("Display tree: {tree}"));
    log.push(format!("Display nn:   {nn_model}"));
    log.push(format!("Display rf:   {rf}"));
    log.push(format!("Debug nn:     {nn_model:?}"));
    log.push(format!("Default:      {}", DecisionTree::default()));

    let scalar_f64 = scalar_mean(&dataset_wrapper[0]);
    log.push(format!("scalar_mean f64: {scalar_f64}"));
    let f32_row = [1.0_f32, 2.0, 3.0];
    log.push(format!("scalar_mean f32: {}", scalar_mean(&f32_row)));

    // === 3. impl Trait ===
    log.push(String::new());
    log.push("=== 3. impl Trait: APIT и RPIT ===".into());

    let apit_result = train_model_apit(&tree, &dataset_wrapper.data);
    log.push(format!("APIT train: {:?}", apit_result));

    let mut rpit_params = vec![1.0, 2.0, 3.0];
    make_adam().optimize(&mut rpit_params, &vec![0.5, 0.5, 0.5], 0.01);
    log.push(format!("RPIT make_adam: {:?}", rpit_params));

    // === 4. Замыкания ===
    log.push(String::new());
    log.push("=== 4. Замыкания: Box<dyn Fn> в роли функций активации ===".into());

    log.push(format!("sigmoid(2.0) = {}", make_sigmoid()(2.0)));

    let relu_nn = NeuralNetwork::new(
        3,
        4,
        1,
        0.01,
        OptimizerType::GradientDescent,
        Box::new(make_relu()),
    );
    log.push(format!("sigmoid-NN predict: {:?}", nn_model.predict(&dataset_wrapper.data)));
    log.push(format!("relu-NN predict:    {:?}", relu_nn.predict(&dataset_wrapper.data)));

    // === 5. Blanket impls и ?Sized ===
    log.push(String::new());
    log.push("=== 5. Blanket impls и ?Sized ===".into());

    log.push(format!(
        "train_via_ref(&tree): {:?}",
        train_via_ref(&tree, &dataset_wrapper.data)
    ));
    describe(&tree, log);
    describe(model_dyn, log); // M = dyn Model — unsized; без ?Sized не компилируется

    // === 6. Const generics и GATs ===
    log.push(String::new());
    log.push("=== 6. Const generics и GATs ===".into());

    let layer: Layer<3, 2> = Layer::filled(0.5);
    let layer_out = layer.predict(&[1.0, 2.0, 3.0]);
    log.push(format!("Layer<3,2>.predict([1,2,3]) = {:?}", layer_out));

    let batch = dataset_wrapper.batch();
    log.push(format!(
        "GAT batch(): срез из {} строк через blanket impl для DatasetWrapper",
        batch.len()
    ));

    // === 7. Any + downcasting ===
    log.push(String::new());
    log.push("=== 7. Any + downcasting ===".into());

    let boxed: Box<dyn Model> = Box::new(NeuralNetwork::new(
        3,
        4,
        1,
        0.01,
        OptimizerType::Adam,
        Box::new(make_sigmoid()),
    ));
    if let Some(nn) = boxed.as_any().downcast_ref::<NeuralNetwork>() {
        log.push(format!(
            "downcast к NeuralNetwork удался: learning_rate = {}",
            nn.learning_rate
        ));
    } else {
        log.push("downcast не удался".into());
    }

    let boxed_tree: Box<dyn Model> = Box::new(DecisionTree::new(2, 2));
    log.push(format!(
        "downcast дерева к NeuralNetwork возможен? {}",
        boxed_tree
            .as_any()
            .downcast_ref::<NeuralNetwork>()
            .is_some()
    ));

    // === 8. Send/Sync ===
    log.push(String::new());
    log.push("=== 8. Send/Sync: Arc<Mutex<Box<dyn Model + Send>>> ===".into());

    // Компиляционные проверки — фиксируют требования на этапе сборки
    assert_send::<DecisionTree>();
    assert_send::<NeuralNetwork>();
    assert_sync::<DecisionTree>();

    let shared: Arc<Mutex<Box<dyn Model + Send>>> =
        Arc::new(Mutex::new(Box::new(DecisionTree::new(2, 2))));

    let handles: Vec<_> = (0..2)
        .map(|i| {
            let shared = Arc::clone(&shared);
            let data = dataset_wrapper.data.clone();
            let labels = dataset_wrapper.labels.clone();
            let mut thread_log: Vec<String> = Vec::new();
            std::thread::spawn(move || {
                let mut guard = shared.lock().unwrap();
                thread_log.push(format!("[поток {i}] fit через Arc<Mutex<Box<dyn Model + Send>>>"));
                guard.fit(&data, &labels, &mut thread_log);
                thread_log
            })
        })
        .collect();
    for handle in handles {
        log.extend(handle.join().unwrap());
    }
    log.push("Оба потока завершились: один dyn Model обучался из разных потоков".into());

    // === 9. Typestate / sealed / HRTB ===
    log.push(String::new());
    log.push("=== 9. Typestate / sealed traits / HRTB ===".into());

    let typed = TypedModel::<Untrained>::new(3, 2);
    let typed = typed.fit(&dataset_wrapper.data, &dataset_wrapper.labels, log);
    let typestate_pred = typed.predict(&dataset_wrapper.data);
    log.push(format!("typestate predict после fit: {:?}", typestate_pred));

    describe_optimizer(&GradientDescentOptimizer, log);
    describe_optimizer(&AdamOptimizer::new(0.9, 0.999, 1e-8), log);

    let means = row_stats(&dataset_wrapper.data, |r| {
        r.iter().sum::<f64>() / r.len() as f64
    });
    log.push(format!("HRTB row_stats (средние по строкам): {:?}", means));
    let maxes = row_stats(&dataset_wrapper.data, |r| {
        r.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    });
    log.push(format!("HRTB row_stats (максимумы по строкам): {:?}", maxes));

    // --- структурированные результаты для карточек фронтенда ---
    serde_json::json!({
        "tree_predictions_fmt": format!("{predictions:?}"),
        "tree_train_fmt": format!("{trained_output:?}"),
        "nn_predictions_fmt": format!("{nn_predictions:?}"),
        "wrapped_fmt": format!("{wrapped_predictions:?}"),
        "upcast_train_fmt": format!("{upcast_train:?}"),
        "upcast_predict_fmt": format!("{upcast_predict:?}"),
        "matrix_sum": matrix_result,
        "optimizer_results_fmt": optimizer_results,
        "factory": factory_names,
        "scalar_f64": scalar_f64,
        "layer_out_fmt": format!("{layer_out:?}"),
        "typestate_fmt": format!("{typestate_pred:?}"),
        "hrtb_means_fmt": format!("{means:?}"),
        "hrtb_max_fmt": format!("{maxes:?}")
    })
}
