# Image search assistant (DP project)

Chatbot (LLM via Ollama + MCP server) that explores the Oxford-IIIT Pets images using a fine-tuned ResNet-18.

## Setup
Python 3.10 or newer is required (the `mcp` package does not support 3.9). A virtual environment is recommended:
```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
(`requirements.txt` lists: torch torchvision scikit-learn matplotlib numpy pillow ollama "mcp<2", with the versions we tested.)
(For an NVIDIA GPU, install the CUDA build of PyTorch from https://pytorch.org/get-started/locally/.)
or
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Dataset
[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/): 7,349 images of 37 cat and dog breeds
(3,680 trainval, 3,669 test), loaded with `torchvision.datasets.OxfordIIITPet`.
License: [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
for research and commercial use; the copyright of the images remains with their owners.
Size: about 800 MB, small enough to fine-tune a ResNet-18 on a laptop.

## Image model
- `python train.py` trains a pretrained ResNet-18 (seed 0). Options: `--seed N`, `--scratch`, `--epochs N`, `--lr X`, `--batch-size N`, `--no-augment` (ablation without data augmentation), `--label-smoothing X`, `--weight-decay X` (AdamW), `--head-lr-mult X`, and `--arch` (`resnet18`, `resnet50`, `mobilenet_v3_large`, `efficientnet_b0`, `convnext_tiny`).
- Each run writes its learning curve (train / validation loss and accuracy, epoch by epoch) to `outputs/history/<run>.csv`.
- `run_all.bat` (Windows) or `./run_all.sh` (Mac/Linux) runs all 6 runs (3 seeds pretrained + 3 seeds scratch).
- The dataset (~800 MB) is downloaded automatically into `data/` the first time.
- Results go to `results.csv`, weights to `models/` (the 6 trained checkpoints, 3 seeds × pretrained/scratch, are included in the repository).
- `outputs/summary.txt` also reports a pretrained ResNet-50 (92.7% top-1); its checkpoints are not in the repository yet, so the MCP server uses `models/resnet18_pretrained_seed0.pt` (see `outputs/model.txt`).

To train the model:
```
python train.py
```

Evaluate all checkpoints (metrics, baselines, figures) and regenerate the files used by the chatbot:
```
python evaluate.py
```
These files are already included in `outputs/`, so this step is only needed after retraining.

Check the MCP server and its 5 tools without any LLM:
```
python mcp_server.py --test
```

## Experiments requested by the peer reviews
`./run_experiments.sh` runs, with the same protocol as the main runs (about 12 hours on an Apple M-series laptop; `QUICK=1 ./run_experiments.sh` runs only seed 0 and skips ConvNeXt, about 5 hours):
a clean ablation of pre-training (from scratch with exactly the pre-trained settings), an ablation of data augmentation,
learning rates 1e-3 and 1e-5, batch sizes 16 and 64, label smoothing 0.1, weight decay 0.05, and three other
pre-trained architectures (MobileNetV3-Large, EfficientNet-B0, ConvNeXt-Tiny). Checkpoints go to `models/experiments/`
(not in the repository, too large), results to `results_experiments.csv` and `outputs/history/`. Then:
```
python evaluate_experiments.py     # outputs/experiments_summary.txt and outputs/learning_curves.png
```

Results (seed 0, test top-1): reference 90.3%; without augmentation 89.1%; lr 1e-3 84.5% and lr 1e-5 86.3%; batch 16
87.9% and batch 64 90.3%; label smoothing 0.1 89.7%; weight decay 0.05 90.5%; MobileNetV3-Large 89.9%;
EfficientNet-B0 92.2% (4.1 M parameters instead of 11.2 M); ConvNeXt-Tiny 94.2% (27.8 M parameters, 2.5 times slower to train). From scratch with exactly the pre-trained protocol: 29.2%.
Only one seed per variant, so differences below one point are not significant.

## Where does the model look? (Grad-CAM)
```
python interpret.py
```
Draws Grad-CAM heat maps for the 12 random errors and 12 random correct predictions (`outputs/gradcam_errors.png`,
`outputs/gradcam_correct.png`), compares them with the pet segmentation masks of the dataset, and measures the test
accuracy after removing one cue at a time (colour, shape, texture, background, animal): `outputs/interpretation.txt`.

## Output for the MCP tools
`count_by` and `filter_images` take an optional `split`: `"all"` (default) or `"test"`, to count only the images the model
never saw during training (89.9% correct there, against 98.6% on the training images).

- `index.csv`: `path, true_label, predicted_label, confidence, top2, top2_conf, top3, top3_conf`, one row per image
- `embeddings.npy`: one 512-number row per image, same order as `index.csv`
- `classes.json`: the 37 class names

## Chatbot (Ollama + MCP)

The chatbot works directly with the files included in `outputs/` (no retraining and no dataset needed; without the images, `classify` returns the top-3 stored in `index.csv`).
* 1-Ensure the Ollama application is running on your machine (on a Mac with Homebrew: `brew install ollama` then `brew services start ollama`).
* 2-Download the default model "tools manager" (if you haven't already):
```
ollama pull qwen2.5:7b
```
Start the interactive chatbot:
```
python chatbot.py
```
* 3- alternative Using the CRIL Ollama API
If you want to use the CRIL server instead of your local machine, use the --host flag (or the OLLAMA_HOST environment variable):
```
python chatbot.py --model llama3.1:8b --host http://HOTE_CRIL:11434
```

## Example Queries

Once the chatbot is running, try asking these questions to test the different tools:
* Test errors/hypotheses (most_confused): "Avec quelles races le modèle confond-il le plus le Staffordshire Bull Terrier, et pourquoi à ton avis ?"
* Test filtering (filter_images): "Montre-moi quelques exemples de chats Persans où le modèle est sûr de sa prédiction à plus de 90 %."
* Test counting (count_by): "Combien d'images de Carlin (pug) le modèle a-t-il trouvé au total ?"
* Test similarity (find_similar): "Trouve-moi les 3 images qui ressemblent le plus à la photo 'Abyssinian_100'."
* Test classification (classify): "Quelles sont les 3 races les plus probables selon le modèle pour le fichier beagle_12 ?"
* Test chaining two tools (most_confused + filter_images): "Avec quelle race le modèle confond-il le plus le Ragdoll ? Montre-moi ensuite des images de cette race prédites à plus de 90 %."

## Chatbot evaluation

Four sets of queries, each with the expected tools and arguments:
- `chatbot_tests.json`: 20 test queries (15 single-tool, 5 that chain two tools), used to improve the prompt;
- `chatbot_tests_extra.json`: 12 control queries (8 chained), not used to tune the prompt, but used to diagnose the
  chained-question failure below, so its scores are somewhat optimistic too;
- `chatbot_tests_v2.json`: 20 more control queries (12 chained, 3 on the test split), written after the peer reviews;
- `chatbot_tests_v3.json`: 12 more queries (8 chained), whose expected answers are computed by the MCP tools themselves.

`eval_chatbot.py` sends them to the LLM and reports the rate of correct tool calls (right tools, and right tools + right
arguments) and whether the final answer is right (it must contain the key fact returned by the expected tools):
```
python eval_chatbot.py                                   # local model (qwen2.5:7b), 20 test queries
python eval_chatbot.py --tests chatbot_tests_v2.json     # another query set
python eval_chatbot.py --model llama3.1:8b               # another local model (ollama pull llama3.1:8b)
python eval_chatbot.py --model llama3.1:8b --host http://HOTE_CRIL:11434
```
Results are written to `outputs/chatbot_eval_<model>.csv` (one row per query) and `outputs/chatbot_eval_<model>.txt` (summary).

Current results (final answer correct / chained queries correct):

| Query set | qwen2.5:7b | llama3.1:8b |
|---|---|---|
| test (20) | 95% / 60% | 70% / 20% |
| extra (12) | 58% / 25% | 42% / 12% |
| v2 (20) | 60% / 33% | 50% / 33% |
| v3 (12) | 58% / 38% | 42% / 12% |

Single-tool queries work (75 to 100% depending on the set). Chained queries often fail: the LLM makes the first call,
then writes its answer without the second one and invents a number (usually "100 images"). `chatbot.py` now rejects
once an answer that contains a number no tool returned, but this does not catch the invented 100, because
`most_confused` already returns `test_images_of_breed: 100`. The `*_sansverif` files are the same evaluations without
this check: it changes nothing for qwen2.5 and costs llama3.1 5 points on two sets.

## Response Example

bot > Le modèle confond le plus le Staffordshire Bull Terrier avec l'American Pit Bull Terrier, suivi de l'American Bulldog et du Boxer. 

Hypothèse : Ces races partagent des similarités dans la morphologie et la taille, ce qui peut rendre leur distinction difficile pour le modèle. Par exemple, tous ces chiens sont de taille moyenne à grande, ont une musculature prononcée et des caractéristiques faciales similaires.