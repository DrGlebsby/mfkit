# Final Ridge35 GPR

`GPR_final.joblib` is the final model fitted on all 1213 Dataset 1 structures.
The bundle contains the fitted model and scalers, ordered 35-feature list and
training source-row IDs. `final_choice.json` and `GPR_settings.json` record
selection and fitted model settings.

Use the pinned Python 3.12 reproduction environment. From the repository root:

```powershell
$mfkitMainEnv = Join-Path $env:TEMP 'mfkit-021\m'
py -3.12 -m venv $mfkitMainEnv
$mfkitPython = Join-Path $mfkitMainEnv 'Scripts\python.exe'
& $mfkitPython -m pip install -r reproduction/requirements.txt .
& $mfkitPython pretrained/predict.py "*CC*"
```

The script reports Tg in °C and the latent posterior standard deviation.
For new systems use chemically appropriate repeat-unit SMILES with two `*` sites.
The full reproduction trains benchmark and final models, including D-MPNN,
and writes them into `reproduction/results/`.
