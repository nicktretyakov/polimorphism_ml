#!/usr/bin/env bash
# Тест всех эндпоинтов rust-ml-server (живой бинарник на :3000)
B=http://127.0.0.1:3000
DATA='"data":[[1,2,3],[4,5,6],[7,8,9]],"labels":[0,1,0]'

echo "=== 1. POST /api/fit (DecisionTree 3/2) ==="
curl -sS -X POST $B/api/fit -H 'Content-Type: application/json' \
  -d "{\"model_type\":\"DecisionTree\",\"max_depth\":3,\"min_samples_split\":2,$DATA}"
echo; echo "=== 2. POST /api/train (DecisionTree) ==="
curl -sS -X POST $B/api/train -H 'Content-Type: application/json' \
  -d "{\"model_type\":\"DecisionTree\",\"max_depth\":3,\"min_samples_split\":2,$DATA}"
echo; echo "=== 3. POST /api/predict (NeuralNetwork, Adam+sigmoid) ==="
curl -sS -X POST $B/api/predict -H 'Content-Type: application/json' \
  -d "{\"model_type\":\"NeuralNetwork\",\"activation\":\"sigmoid\",\"nn\":{\"input\":3,\"hidden\":4,\"output\":1,\"lr\":0.01,\"optimizer\":\"Adam\",\"activation\":\"sigmoid\"},$DATA}"
echo; echo "=== 4. POST /api/factory (RandomForest — default fit из трейта Model) ==="
curl -sS -X POST $B/api/factory -H 'Content-Type: application/json' \
  -d "{\"model_type\":\"RandomForest\",\"num_trees\":10,\"max_depth\":4,\"min_samples_split\":3,$DATA}"
echo; echo "=== 5. POST /api/optimize (валидные params/gradients) ==="
curl -sS -X POST $B/api/optimize -H 'Content-Type: application/json' \
  -d '{"params":[1.0,2.0,3.0],"gradients":[0.1,0.2,0.3],"lr":0.01}'
echo; echo "=== 6. POST /api/optimize (gradients короче — НАСТОЯЩАЯ паника + catch_unwind) ==="
curl -sS -X POST $B/api/optimize -H 'Content-Type: application/json' \
  -d '{"params":[1.0,2.0,3.0],"gradients":[0.1,0.2],"lr":0.01}'
echo; echo "=== 7. POST /api/matrix (строка 0 → Array1<f32>::sum()) ==="
curl -sS -X POST $B/api/matrix -H 'Content-Type: application/json' \
  -d "{\"row\":0,$DATA}"
echo; echo "=== 8. POST /api/run_main — ключевые строки конвейера ==="
curl -sS -X POST $B/api/run_main -H 'Content-Type: application/json' \
  -d "{\"nn\":{\"input\":3,\"hidden\":4,\"output\":1,\"lr\":0.01,\"optimizer\":\"Adam\",\"activation\":\"sigmoid\"},$DATA}" \
  | python3 -c "
import json,sys
d = json.load(sys.stdin)
assert d['ok'], d
for line in d['log']:
    print(line)
"
echo "=== 9. GET / — раздача embedded фронтенда ==="
curl -sS -o /dev/null -w "HTTP %{http_code}, %{size_download} bytes\n" $B/
