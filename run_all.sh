#!/bin/bash
# Every experiment in the README, in order. D = folder made by nabda.prepare.
set -e
D=${D:-data}; PY=${PY:-python}; R=${R:-runs}
fit() { [ -f $R/$1/done ] || { $PY -m nabda.train fit --data $D --out $R/$1 "${@:2}" > $R/$1.log 2>&1 && touch $R/$1/done; echo "$1 done $(tail -1 $R/$1.log)"; }; }
mkdir -p $R
fit cnn --model cnn --epochs 20 --lr 2e-3
fit cnn_leaddrop --model cnn --epochs 20 --lr 2e-3 --lead-drop 0.3 --evals 5   # a fair rival for the few-lead test
[ -f $R/mae/done ] || { $PY -m nabda.train pretrain --data $D --out $R/mae --lr 2e-3 --epochs 35 > $R/mae.log 2>&1 && touch $R/mae/done; }
fit vit_mae --model vit --init $R/mae/last.pt --epochs 12 --lead-drop 0.3
fit vit_scratch --model vit --epochs 15 --lead-drop 0.3
# How much do we gain when labels are rare?
for f in 0.01 0.1; do
  ep=60 ev=15; [ $f = 0.1 ] && ep=25 ev=5
  fit cnn_$f --model cnn --fraction $f --epochs $ep --evals $ev --lr 2e-3
  fit scratch_$f --model vit --fraction $f --epochs $ep --evals $ev
  fit mae_$f --model vit --init $R/mae/last.pt --fraction $f --epochs $ep --evals $ev
done
$PY -m nabda.evaluate predict --runs $R --data $D
$PY -m nabda.evaluate report --runs $R --data $D --out results
$PY -m nabda.faithful --ckpt $R/vit_mae/best.pt --data $D --out results
$PY -m nabda.figures
$PY -m nabda.export --ckpt $R/vit_mae/best.pt --results results/results.json
$PY -m nabda.demo --data $D
$PY -m nabda.bench --data $D
