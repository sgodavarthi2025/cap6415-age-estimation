# CAP 6415 Generative Prompt Age Estimation

My goal in this competition was to predict the age specified in the prompt for each generated portrait. Kaggle measures prediction error using root mean squared error (RMSE) in years. Lower is better.

## The data I used

I used the official competition data. The original ZIP contains 424 labeled training images and 48 of the 96 images listed in `test.csv`. The separately released test ZIP contains the other 48. I used the ages in `training.csv` to fit the regression models. Both data archives are available through the [competition Data tab](https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation/data).

## What my CSV represents

I used the prompt age as the prediction target. For example, if the generator was asked for a portrait of a 45-year-old, the target is 45 even if the portrait looks younger or older. This matters because a general face-age model can give a useful signal while still making systematic errors on generated images. The regression step lets me fit that signal to the ages in the competition's training data.

I used `test.csv` as the source of truth for output rows. The `Image` column contains the requested JPEG filenames, and the `Age` column contains my model's predicted ages. I kept the filenames in the order used by Kaggle. The earlier public files contain the training mean for test images that were unavailable at the time. For my final file, both official archives together provided all 96 requested images.

## How I compared my models

I evaluated predictions with RMSE. I square each prediction error, average the squared errors, and take the square root. That calculation gives larger misses more influence and expresses the final result in years. I used the mean training age as a baseline because it gives a reference point for how much information the images add.

For local validation, I split the labeled images into five folds. For each run I fitted the age regressor on four folds and predicted the fifth, repeating this until each labeled image had a held-out prediction. I used those errors to compare feature combinations and settings. Because I used the local results to choose the model, I report them as model-selection results. Kaggle's public scores come from a separate set of hidden labels.

### Version 1 — My ResNet-18 baseline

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

I kept the image feature extractor fixed and fitted the age regressor using the competition labels. Kernel ridge regression uses similarities between image features to make predictions. The linear kernel works directly with feature similarity, while the RBF kernel lets the relationship vary more flexibly with distance. Regularization limits how closely the model follows individual training examples.

### Version 2 — How I added DINOv2 and age features

For my second submission, I used pretrained [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) and a [ViT age classifier](https://huggingface.co/nateraw/vit-age-classifier). The regression models used class tokens, average patch tokens, and the age classifier's probability vector. I used the same five folds as version 1 to compare feature combinations. The best single model scored 5.710 locally. The selected three-model average scored **5.661 locally** and **5.50 on Kaggle's public leaderboard**.

The DINOv2 features gave me a general description of each portrait, while the age classifier added information specific to age. I compared those sources alone and together on the same validation folds. I used the average of three regressors because it performed better locally than the strongest single model I tested for this version.

### Version 3 — What I used for my final submission

For my final submission, I used an ensemble that combines features from DINOv2 Small, DINOv2 Base, and the ViT age classifier. It uses both full portraits and upper-center crops, with features from multiple layers. I compared direct age regression with age-class targets using two five-fold splits, with seeds 42 and 137. The selected ensemble averages three kernel ridge regressors. Those same validation splits informed model selection.

| Model | Seed 42 local RMSE | Seed 137 local RMSE | Kaggle public RMSE |
| --- | ---: | ---: | ---: |
| Version 2 | 5.661 | 5.656 | 5.50 |
| Version 3 | 5.406 | 5.288 | **4.70** |

I ran the final script locally to generate `submission_final.csv`. It preserves the predictions from my 4.70 public submission for the first 48 images and uses the same ensemble to predict the remaining 48.

The upper-center crops reduced the amount of background in some views, while the full portraits retained context. I compared combining the two views with using full portraits alone. I also compared direct regression with predicting a distribution over the training ages. The final ensemble used direct regression and combined feature sets from whole-image, crop, and intermediate-layer representations.

## My Kaggle submissions

| File I submitted | Public RMSE | Selected for private scoring |
| --- | ---: | --- |
| `submission_public.csv` | 9.63 | No |
| `submission_public_v2.csv` | 5.50 | No |
| `submission_public_v3.csv` | 4.70 | No |
| `submission_final.csv` | **4.70** | **Yes** |

I selected `submission_final.csv` for private scoring. It earned the same public score as version 3 because it kept the same predictions for the public images. The table shows public scores. Kaggle calculates the private score from hidden labels.

## Reproduce my four Kaggle submissions

I used Windows, Python 3.13.15, and a CPU. I opened the folder containing my Python scripts in File Explorer, clicked the address bar, typed `powershell`, and pressed Enter.

### 1. How I set up Python and located my data

I created a virtual environment in that folder and installed the packages listed in `requirements.txt`. I only need to repeat this setup if I use a new folder or environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

I kept both official ZIP files in Downloads and set their paths in PowerShell. If my downloaded filenames differ, I update the corresponding path before running the scripts.

```powershell
$originalZip = "$env:USERPROFILE\Downloads\cap6415-competition-generative-prompt-age-estimation.zip"
$testZip = "$env:USERPROFILE\Downloads\GenerativePromptAgeEstimation-testset.zip"
```

### 2. The commands I use to generate each CSV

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


## How I reproduced my final submission in Colab

I included a [standalone notebook](CAP_6415_Final_Submission_File.ipynb) with my final prediction workflow. I uploaded both official ZIPs to Colab's Files panel and ran the notebook from top to bottom. The notebook contains the model and prediction code it needs, installs the pinned Python packages, and downloads the pretrained weights on the first run.

My saved notebook output shows that the regenerated CSV contained all 96 predictions and matched my submitted file byte for byte. The last cell saves and downloads `submission_final.csv`.

## What I checked for my final submission

I checked that the two official archives covered all requested test images and that my CSV contained exactly 96 prediction rows. I kept the original filename order, and I verified that every age was finite. I uploaded the final CSV to Kaggle and selected it for private scoring. I included that same CSV in this repository alongside the scripts and setup instructions so the result can be reproduced.
