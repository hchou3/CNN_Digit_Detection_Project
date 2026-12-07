# Final Project CNN

## Running the graded code

1. Create the course environment: `conda env create -f cv_proj.yml` then `conda activate cv_proj`.
   Run `pip install -r requirements.txt` for matplotlib, needed for the graphs

2. Download weights from GT Box and put them in `weights/`:
   https://gatech.box.com/s/av91p2yf15tvti1m6791o6toibzhwa3n

3. From the repository folder, run:

   python run.py

run.py reads input_images/1-5 and writes the annotated results to graded_images/1.png to 5.png, printing each reading. (~15 sec).

To also write the failure cases in input_images/failures/ and the report's Figure 3 to failure_images/, uncomment the two lines at the end of run.py ( ~8 minutes in total).

Runtime on a CPU: about 2 minutes in total, most of it on the four large failure photos.
To skip the failure cases, remove the `input_images/failures` folder.

## Folders

| Path                   | Contents                                                                                            |
| ---------------------- | --------------------------------------------------------------------------------------------------- |
| `run.py`               | The pipeline: proposals, classification, NMS, row grouping, rotation fallback                       |
| `tools.py`             | Noise estimate, denoising, lighting fix, MSER proposals, box filters, windows                       |
| `get_labels.py`        | Converts SVHN `digitStruct.mat` files to JSON box labels                                            |
| `preprocess/`          | Digit and background crops, train/val split (`preprocess.py`); proposal crops (`proposal_crops.py`) |
| `training/`            | Dataset and augmentation, Model A and Model B, training loop                                        |
| `experiments/`         | Evaluation, oracle analysis, robustness sweep, plots, graded image selection                        |
| `experiments/results/` | Training histories and pipeline CSVs used in the report                                             |
| `input_images/`        | Graded photos (1-5) and failure photos                                                              |
| `weights/`             | Trained weights (download from GT Box)                                                              |

## Reproducing the results

Download SVHN Format 1 (`train.tar.gz`, `test.tar.gz`) from http://ufldl.stanford.edu/housenumbers/
and extract them to `data/train` and `data/test`. Run every command from the repository folder.

```
#Preprocessing
mkdir -p data/processed
python get_labels.py                         # data/processed/boxes_*.json
python -m preprocess.preprocess              # data/processed/train, val, test .npz

#Training
python -m training.train --model a --epochs 50
python -m training.train --model b --epochs 40
python -m experiments.experiment --model a --run CustomCNN-50-Epochs   # Generate curves, confusion, test scores
python -m experiments.experiment --model b --run VGG16-40-Epochs

# Tables and failure analysis
python -m experiments.evaluate --n 300 --seed 2 --tag final_a --diagnose
python -m experiments.evaluate --n 300 --seed 2 --model b --tag final_b --diagnose
python -m experiments.robustness             # experiments/results/robustness.csv
python -m experiments.plot_robustness        # Figure 2
```

Baseline set is `--n 200 --seed 0` and the held-out set is `--n 300 --seed 2`.
