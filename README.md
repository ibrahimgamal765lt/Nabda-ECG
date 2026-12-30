# Nabda: finding heart problems in ECGs

Nabda (نبضة, "heartbeat") reads a 10-second ECG and checks it for 13 findings, such as heart attack signs, atrial fibrillation and bundle branch blocks. It works with a hospital's 12 leads or with a single lead, like a smartwatch, and it can run fully in a web browser, so the recording never leaves the device.

**[Try the live demo](https://ibrahimgamal765lt.github.io/nabda/)** in your browser. A personal project by Ibrahim Gamal.

**For research and teaching only. It is not a medical device and must not be used to diagnose anyone.**

![The browser demo reading an ECG with atrial fibrillation](docs/demo.png)

## The problem

An ECG is quick and cheap to record, but reading one takes training. That makes three things hard for an AI model, and Nabda tries an answer to each:

| Difficulty | What Nabda does |
| --- | --- |
| Labels need experts, so they are expensive | Learns the shape of heartbeats from unlabelled ECGs first |
| Many models need all 12 leads | Works with any set of leads, even one |
| A model can get worse at a new hospital | Measures where it fails on ECGs from a second hospital |

## Main results

AUROC is the chance that a sick patient gets a higher score than a healthy one. 0.5 is guessing and 1.0 is perfect.

- **0.923 mean AUROC** over the five PTB-XL diagnostic groups, on 1,904 patients the network never saw.
- **Pre-training without labels helps.** It raised AUROC from 0.902 to 0.923, and from 0.770 to 0.834 with only 1% of the labels.
- **It keeps working with one lead.** From lead I alone it scores 0.83, against 0.69 for a CNN trained for the same task. With all 12 leads the CNN is slightly better (0.930).
- **Tested at a second hospital** in another country, on 43,655 ECGs. Most findings held up; two fell clearly, and the results below say which.

## How it works

| Part | Idea |
| --- | --- |
| Lead-aware transformer | One token per lead per half second, so any set of leads works. 2.3 million parameters. |
| Self-supervised pre-training | A masked autoencoder hides 75% of the ECG and learns to redraw it, without labels. |
| Strong baseline | A 1D ResNet (a convolutional network), trained on the same patients. |
| Testing | Unseen patients, a second hospital, confidence intervals by patient, results by age and sex. |
| Calibration and alert levels | Platt scaling, and conformal thresholds aimed at 90% sensitivity. |
| Explanations | A map of what raised the score, with a test of whether the map can be trusted. |
| Deployment | A 2.8 MB int8 ONNX model behind FastAPI, and the same network in plain JavaScript. |

## Run it

The trained model is included, so no data is needed:

```bash
pip install -r requirements.txt
uvicorn nabda.api:app --port 8000   # demo: http://localhost:8000, API docs: /docs
pytest -q                           # 9 tests; one needs Node.js
```

`POST /api/predict` takes `signal` (one list of values per lead), `leads` (their names), `fs` (samples per second) and `unit` (`mV` or `uV`). It returns a probability, an alert level and a flag for each finding.

There is also a `Dockerfile`, but the image has not been built and tested yet.

## Results in detail

**Unseen patients.** Mean AUROC over the five PTB-XL superclasses, fold 10, with 95% intervals from 1,000 resamples of patients.

| Model | AUROC | 95% interval |
| --- | --- | --- |
| Transformer, no pre-training | 0.902 | 0.893 to 0.910 |
| Transformer, pre-trained | 0.923 | 0.916 to 0.930 |
| CNN | 0.930 | 0.924 to 0.937 |
| CNN and pre-trained transformer together | 0.931 | 0.925 to 0.938 |

For comparison, the best single model in the [PTB-XL benchmark paper](https://arxiv.org/abs/2004.13701) scored 0.930 and its ensemble 0.934. A transformer [pre-trained on about 1 million ECGs](https://arxiv.org/abs/2410.13867) reached 0.935. This one saw 17,418 and trained on 4 CPU cores.

**Fewer leads.** This is why the transformer is the deployed model. The first three columns are mean AUROC over the five superclasses.

| Model | 12 leads | Leads I and II | Lead I only | Atrial fibrillation, lead I only |
| --- | --- | --- | --- | --- |
| CNN | 0.930 | 0.789 | 0.652 | 0.843 |
| CNN, trained with missing leads | 0.928 | 0.837 | 0.691 | 0.903 |
| Transformer, pre-trained, trained with missing leads | 0.923 | 0.878 | 0.827 | 0.961 |

These are hospital recordings with leads removed. A real smartwatch signal is noisier, so expect less.

**Few labels.** With 1% of the labelled patients the pre-trained transformer passes the CNN (0.834 against 0.827). With 10% they are level (0.901 against 0.903). Each point is one training run, so small gaps are not certain.

![Mean AUROC against the share of labelled patients used](results/few_labels.png)

**Second hospital.** AUROC is 0.97 for right bundle branch block and left ventricular hypertrophy, and 0.94 for heart attack signs (only 122 cases). Two findings fall clearly: atrial fibrillation from 0.977 to 0.910, and left bundle branch block from 0.994 to 0.791. Part of the second drop may come from the labels, because that hospital uses one code for the full block and for blocks of one branch.

![AUROC at the training hospital and at the second hospital](results/second_hospital.png)

**Alert levels.** They were set on fold 9 to catch 90% of the sick patients. On test patients they caught 85% to 100%, depending on the finding. At the second hospital, left bundle branch block fell to 51% and first degree AV block to 74%. Setting the levels again with 2,000 local ECGs raised these to 76% and 94%, with more false alarms, but lowered atrial fibrillation from 95% to 84%.

**Who does it miss?** At the heart attack alert level it caught 91% of men and 86% of women, and 93% of people aged 70 and over but only 79% of those under 50 (only 38 ECGs). Any real use would have to close these gaps first.

**Can the map be trusted?** Removing the most highlighted 10% of the tokens lowered the score 1.6 to 7 times more than the arithmetic of the average alone explains. Removing a random 10% changed almost nothing. So the map points at parts the network relies on. It does not show that the network's reason is medically right.

**Speed.** Median time per ECG on 2 CPU threads:

| File | Size | Time | AUROC |
| --- | --- | --- | --- |
| float32 | 10.2 MB | 19 ms | 0.923 |
| int8 | 2.8 MB | 10 ms | 0.923 |

All numbers are in [`results/`](results).

## Two bugs worth reading about

1. **Pre-training that did not learn.** The loss stopped at 0.247, when drawing a flat line scores 0.287. Giving each lead its own input layer and giving each attention head a starting preference for nearby moments brought it to 0.056. See `PerLead` and `near` in [`nabda/models.py`](nabda/models.py).
2. **Quantization that did nothing.** The int8 file had the same size as the float file. The exporter had put the weights behind Transpose nodes, and the quantizer skipped them silently. Folding constants first fixed it. See [`nabda/export.py`](nabda/export.py).

## Train it again

About 4 hours on 4 CPU cores. A CUDA GPU is used if there is one, but that path has not been tested.

```bash
B=https://physionet-open.s3.amazonaws.com     # 4.3 GB in total
curl -o ptbxl.zip $B/ptb-xl/ptb-xl-1.0.3.zip
curl -o chapman.zip $B/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip
python -m nabda.prepare --ptbxl ptbxl.zip --chapman chapman.zip --out data
bash run_all.sh
```

To check only the included model, run `python -m nabda.bench --data data` after the `prepare` step.

## Limits

- One training country, 100 Hz signals, and labels that often come from a single cardiologist or a machine report checked by one.
- One random seed per model.
- Fold 9 chose the checkpoint, the calibration and the alert levels. A separate group for each would be cleaner.
- The transformer without pre-training was stopped after 14 of 15 rounds by a time limit. Its validation score had levelled off (0.9123, then 0.9126).
- Percentages and alert levels were set for 12 leads and are less reliable with fewer.

## Data and credits

| Dataset | Used for | ECGs |
| --- | --- | --- |
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), Germany | Training (folds 1 to 8), choices (fold 9), test (fold 10) | 21,799 from 18,869 patients |
| [Chapman, Shaoxing and Ningbo 1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/), China | Test only | 43,655 of 45,152 (the rest had broken files or a flat lead) |

Both are public, de-identified and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No patient is in two PTB-XL groups. The datasets are not in this repository, except for 11 PTB-XL test recordings used as examples in `web/samples.json`, reduced to 8 leads. Please cite Wagner et al. (2020) and Zheng et al. (2020, 2022) if you use the data.
