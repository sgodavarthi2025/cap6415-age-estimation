# CAP 6415 Generative Prompt Age Estimation

My goal in this competition was to predict the age specified in the prompt for each generated portrait. Kaggle measures prediction error using root mean squared error (RMSE) in years. Lower is better.

## Data

I used the official competition data. The original ZIP contains 424 labeled training images and 48 of the 96 images listed in `test.csv`. The separately released test ZIP contains the other 48. I used the ages in `training.csv` to fit the regression models. Both data archives are available through the [competition Data tab](https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation/data).

## Models and results

### Version 1 — ResNet-18

My first model used a pretrained ResNet-18 to extract a 512-dimensional feature vector from each portrait. The preprocessing resized, center-cropped, and normalized each image. I averaged the features from the original and horizontally flipped image. I then used kernel ridge regression to predict age from those features.

I compared a mean-age baseline with linear and radial basis function (RBF) kernels, using five shuffled folds with seed 42. The best candidate was RBF regression with gamma 2 and regularization strength 0.1.

| Method | Five-fold local RMSE |
| --- | ---: |
| Mean-age baseline | 29.624 |
| Linear, alpha 0.1 | 9.775 |
| Linear, alpha 1 | 11.012 |
| Linear, alpha 10 | 17.444 |
| RBF, alpha 0.1 | 9.264 |
| RBF, alpha 1 | 10.224 |
| RBF, alpha 10 | 15.413 |

My first Kaggle submission scored **9.63 public RMSE**.

### Version 2 — DINOv2 and age features

For my second submission, I used pretrained [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) and a [ViT age classifier](https://huggingface.co/nateraw/vit-age-classifier). The regression models used class tokens, average patch tokens, and the age classifier's probability vector. I used the same five folds as version 1 to compare feature combinations. The best single model scored 5.710 locally. The selected three-model average scored **5.661 locally** and **5.50 on Kaggle's public leaderboard**.

### Version 3 — Final model

For my final submission, I used an ensemble that combines features from DINOv2 Small, DINOv2 Base, and the ViT age classifier. It uses both full portraits and upper-center crops, with features from multiple layers. I compared direct age regression with age-class targets using two five-fold splits, with seeds 42 and 137. The selected ensemble averages three kernel ridge regressors. Those same validation splits informed model selection.

| Model | Seed 42 local RMSE | Seed 137 local RMSE | Kaggle public RMSE |
| --- | ---: | ---: | ---: |
| Version 2 | 5.661 | 5.656 | 5.50 |
| Version 3 | 5.406 | 5.288 | **4.70** |

I ran the final script locally to generate `submission_final.csv`. It preserves the predictions from my 4.70 public submission for the first 48 images and uses the same ensemble to predict the remaining 48.

## My Kaggle submissions

| File I submitted | Public RMSE | Selected for private scoring |
| --- | ---: | --- |
| `submission_public.csv` | 9.63 | No |
| `submission_public_v2.csv` | 5.50 | No |
| `submission_public_v3.csv` | 4.70 | No |
| `submission_final.csv` | **4.70** | **Yes** |

I selected `submission_final.csv` for private scoring. It earned the same public score as version 3 because it kept the same predictions for the public images. The table shows public scores. Kaggle calculates the private score from hidden labels.

## Reproduce my four Kaggle submissions

I used Windows, Python 3.13.15, and a CPU. To reproduce my results, open the folder that contains the Python scripts in File Explorer. Click the address bar, type `powershell`, and press Enter.

### 1. Set up Python and point to the data

Create the environment and install the packages once per folder.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Leave the two official ZIP files in Downloads. Set these paths in PowerShell and adjust the filenames if your downloads use different names.

```powershell
$originalZip = "$env:USERPROFILE\Downloads\cap6415-competition-generative-prompt-age-estimation.zip"
$testZip = "$env:USERPROFILE\Downloads\GenerativePromptAgeEstimation-testset.zip"
```

### 2. Run the command for the CSV you want

**First public submission (9.63 public RMSE)**

```powershell
.\.venv\Scripts\python.exe build_submission.py $originalZip submission_public.csv --public
```

**Second public submission (5.50 public RMSE)**

```powershell
.\.venv\Scripts\python.exe build_submission_v2.py $originalZip submission_public_v2.csv --public
```

**Third public submission (4.70 public RMSE)**

```powershell
.\.venv\Scripts\python.exe build_submission_v3.py $originalZip submission_public_v3.csv --public
```

**Final submission (4.70 public RMSE, selected for private scoring)**

```powershell
.\.venv\Scripts\python.exe run_final_submission.py $originalZip $testZip
```

Each command writes its CSV in the current folder. The first run for each model downloads its pretrained weights and may take several minutes. The public commands use the original archive and fill unavailable images with the mean training age of 52.14. The final command uses both ZIPs and produces image-based predictions for all 96 rows. It verifies the header, filename order, and numeric predictions, then prints **Verified 96 predictions**.
