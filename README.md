# CAP6415 Generative Prompt Age Estimation

This project predicts the age specified in the prompt that generated each image. Kaggle measures prediction error with root mean squared error (RMSE), in years. Lower is better.

## Data

Download the ZIP from the [competition Data tab](https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation/data) using your authorized Kaggle account. The ZIP contains labeled filenames and ages in training.csv, filenames to predict in test.csv, and JPEG images. The archive used for the results below had 424 labeled images and 48 images for the 96 requested predictions. The course competition has a later release for the remaining test images. Keep the archive local.

## Method

1. Resize, center-crop, and normalize each RGB image with the pretrained ResNet-18 preprocessing recipe.
2. Remove the ImageNet classifier and extract a 512-dimensional feature vector. Average the original and horizontally flipped features, then normalize the result to unit length.
3. Fit kernel ridge regression to centered training ages. Compare linear and radial basis function (RBF) kernels at regularization strengths 0.1, 1, and 10. Use gamma 2 for the RBF kernel. Clip estimates to the age range of the fitting data.
4. Use five shuffled folds with NumPy random seed 42. For each candidate, generate predictions for each held-out fold using the other four folds, and calculate RMSE over all held-out predictions. Refit the lowest-RMSE candidate on all available labeled images before predicting the Kaggle rows.

Only the official competition labels are used to fit the age regressor. The feature extractor uses the official Torchvision ImageNet weights. The same cross-validation scores are used for model selection and are reported as local scores.

## Reproduce the run

The run was tested on Windows with Python 3.13.15 and a CPU. Open PowerShell in the repository folder. Put the Kaggle ZIP at data/competition.zip or substitute its actual path below. The first run downloads the pretrained weights. An existing official weights file can be passed via the optional --weights argument.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_submission.py data/competition.zip submission_public.csv --public
```

The public-mode command produces all 96 rows. Each unavailable image receives the mean age of the training labels (52.14 years in the observed archive). Available images receive model predictions.

Once all 96 images are in the updated ZIP, run:

```powershell
.\.venv\Scripts\python.exe build_submission.py data/competition.zip submission_final.csv
```

This command checks that all requested images are present before training and writing the final CSV. Its output has the headers Image and Age, one row per test.csv filename in the original order, and predictions rounded to two decimals.

## Results

| Method | Five-fold local RMSE (years) |
| --- | ---: |
| Mean age baseline | 29.624 |
| Linear, alpha 0.1 | 9.775 |
| Linear, alpha 1 | 11.012 |
| Linear, alpha 10 | 17.444 |
| RBF, alpha 0.1 (selected) | 9.264 |
| RBF, alpha 1 | 10.224 |
| RBF, alpha 10 | 15.413 |

Kaggle public leaderboard RMSE was **9.63** (as displayed on December 3, 2026) for the completed submission of submission_public.csv. Kaggle scored it against hidden labels. The private leaderboard score is pending.

## Submission

On Kaggle, use **Submit Prediction → File Upload → Browse Files** and select the generated CSV. Check the **Submissions** tab for the score. Provide the GitHub repository link through the course's designated submission channel.

## Second model

The second script uses fixed public pretrained [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) and [ViT age classifier](https://huggingface.co/nateraw/vit-age-classifier) revisions. It extracts the class token and mean patch token from each model, and uses the age classifier's probability vector as an additional feature. It fits kernel ridge regression to the competition's training labels and compares individual feature sources, combined features, and an average of the strongest distinct candidates. It uses the same five-fold split as the first run. These local scores are used to select the model.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_submission_v2.py data/competition.zip submission_public_v2.csv --public
```

For the complete release, run the same script with the updated archive, change the output to submission_final.csv, and omit --public.

The selected three-model average achieved **5.661 years local RMSE**. The best single combined-feature model scored 5.710. The earlier ResNet-18 model scored 9.264 using the same folds. Kaggle's score for the second file is pending.
