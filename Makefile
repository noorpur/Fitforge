.PHONY: install test download features train rank report full laptop

install:
	python -m pip install -e ".[dev]"

test:
	pytest -q

download:
	python -m fitforge_full.data download --config configs/default.yaml

features:
	python -m fitforge_full.features --config configs/default.yaml

train:
	python -m fitforge_full.train --config configs/default.yaml --n-trials 80 --n-repeats 3

rank:
	python -m fitforge_full.active_learning --config configs/default.yaml --input examples/candidate_variants.csv

report:
	python -m fitforge_full.report --config configs/default.yaml

full:
	bash scripts/run_full_pipeline.sh configs/default.yaml 80 3

laptop:
	bash scripts/run_laptop_benchmark.sh
