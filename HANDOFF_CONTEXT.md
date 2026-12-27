# Thesis Handoff Context, Rules & Current State

> **Last updated:** 2026-12-27
> **Purpose:** Single self-contained handoff file for resuming the thesis project cleanly in a new session. Does **not** replace `AGENTS.md`, and respects all file exclusions below.

---

## 1. Project, Repository & Document Metadata

- **Thesis:** *A Unified Benchmark of Grokking Predictors in Neural Networks*
- **Workspace:** `/Users/jonathanjohn/Documents/grokking-benchmark`
- **Active Google Doc ID:** `1smRJN05UV-BjfmoqNHTE3luKd9xoSw2aQEUXZDav15Y`
  - URL: https://docs.google.com/document/d/1smRJN05UV-BjfmoqNHTE3luKd9xoSw2aQEUXZDav15Y/edit
- **Hardware & Stack:** Python, PyTorch, Apple Silicon (`mps`, with CPU `float64` fallback for SVD / eigenvalue decomposition).
- **Base commit before this file:** `d593da2` (`origin/main`: *Add predictor-level superiority_index, remove exploratory Higher-MI rows, refresh analysis outputs, and add chat handoff rule*).
- **Global skill path:** `wikipedia-humanizer` at `/Users/jonathanjohn/.gemini/config/skills/wikipedia-humanizer/SKILL.md`.
- **Workspace skills:** `indian-english` at `/Users/jonathanjohn/Documents/grokking-benchmark/.agents/skills/indian-english/SKILL.md`.
- **Uncommitted local files (intentionally NOT committed with this file):**
  - 6 modified files under `graphify-out/` (`.graphify_labels.json`, `GRAPH_REPORT.md`, `cache/stat-index.json`, `graph.html`, `graph.json`, `manifest.json`) rebuilt by post-commit `graphify` hook.
  - 3 untracked helper files:
    - `Weight-PCA_Explained.pdf` (5-page DIN A4 plain-English visual guide to Weight-PCA).
    - `HTSR-Alpha_Explained.pdf` (5-page DIN A4 plain-English visual guide to HTSR Alpha, built with ReportLab + DejaVu Unicode fonts + 300-DPI Matplotlib figures).
    - `06_Code/scripts/animate_svd.py` (interactive/animated `numpy` + `matplotlib` 2D SVD explainer `W = U Σ V^T` with sliders, presets, Play/Pause, `--save-gif`, and live `EffRank`/`NormEffRank` matching `weight_pca.py`; verified `< 1e-12` error across 6 matrices).

---

## 2. Non-Negotiable Rules & Exclusions

1. **Excluded files and folders (MUST NOT read, search, or modify unless user explicitly overrides):**
   - `context.md`
   - `context_current.md`
   - `archive/` (and anything inside it)
   - `CLAUDE.md`
2. **Graphify before source files:** Inspect `graphify-out/GRAPH_REPORT.md` (or `graph.json` / `manifest.json`) before reading source files. Never recursively scan the whole repo unnecessarily.
3. **Strict grounding:** Every claim, number, layer mapping, formula, and edit must be grounded directly in actual code, saved experiment JSONs, or primary PDFs in `04_Literature/Papers/` (and `04_Literature/Papers/Predictors/`). Never trust docstrings alone — always cross-check primary PDFs and executed code.
4. **Terminology (Nanda convention):** Always use **test accuracy**, **test loss**, and **training accuracy** (never "validation loss" in our own prose).
5. **Hardware portability:** Target PyTorch + Apple Silicon (`MPS`); avoid CUDA-only operations; move SVD/eigenvalue computations to CPU `float64` where MPS lacks `float64` or reliable SVD.
6. **Spreadsheets:** Always use Google Sheets — never Excel or `.xlsx`.
7. **Prohibited services:** Never use direct Firebase connections, external auth providers, production credentials, or secret management systems.
8. **Shared model rule:** `transformer_four_head.py` (referred to generally as the shared model architecture) is shared across training, predictors, and evaluation. Clearly distinguish shared model changes, predictor-specific changes, and postponed decisions. Never describe untouched code as deleted or postponed decisions as completed.
9. **Predictor evaluation order:** L2 Norm → Dropout → Spectral → AGE → HTSR Alpha → Correlation Traps → Weight-PCA → Higher-MI → Commutator Defect. (Work sequence only — never delete earlier predictor code when moving on.)
10. **Experiment prerequisite:** Reproduce Nanda et al. grokking before predictor benchmarking. (Completed on `(a + b) mod 113`, 5 seeds, `configs/nanda_unified.yaml`.)

---

## 3. Communication, Language & Writing Workflow Rules

1. **Reply language:**
   - Default: **natural Indian English** (apply `.agents/skills/indian-english/SKILL.md` on every reply — calm, direct, grammatically correct, no American corporate/conversational filler, no British default, no caricature).
   - If the user writes in **Hindi / Hinglish** (or asks for Hinglish): reply in natural **Hinglish** (Roman script).
2. **Conciseness & no extra questions:** Keep answers direct, crisp, and to the point. Avoid long lectures or unsolicited commentary. Never ask unnecessary follow-up questions at the end (only ask if genuinely blocked, at most one question).
3. **Plain/simple English rule (for guides, explanations, PDFs, bullets):**
   - Use short, everyday sentences and plain verbs (`use`, `get`, `drop`, `check`, `mean`, `pass`, `fail`).
   - Avoid dense textbook words (`proceeds`, `magnitude concentrates`, `retrospective`, `probability mass`).
   - **Never replace exact ML/math terms with cheap substitutes** — keep `vector`, `weight matrix`, `correlation matrix`, `SVD`, `singular values`, `eigenvalue`, `Shannon entropy`, `effective rank`, `empirical spectral density (ESD)`, `power-law tail`, `exponent`, `maximum likelihood estimation (MLE)`, `Kolmogorov–Smirnov (KS) distance`, `activations`, `gradients`, `embeddings`, `1D bias vectors`, `Gaussian`, `CCDF`, `correlation traps`, etc.
4. **Manual writing / exact-curate workflow:**
   - Do **not** alter the user's sentence structure or word order unless explicitly asked.
   - When the user pastes paraphrased text saying *"do not paraphrase anymore, just curate"*, place their exact text verbatim, restoring only stripped `$$...$$` equations, exact technical terms corrupted by paraphrasing (e.g. `correlation pits` → `correlation traps`), paste artifacts (e.g. accidental auto-links `[file.py](http://...)`), and IU formatting.
   - Always check live document indices with `gdocs readonly dump-body` before index-based edits (indices shift after Auto-LaTeX Equations converts `$$...$$` to inline images).
   - Verify balanced parentheses, paired `$$` delimiters, zero `\_`, zero stray `http:` paste links, and intact adjacent headings after every Google Doc mutation.
5. **IU Thesis `"Edit"` rule:** Preserve sentence structure and word order while applying IU formatting, fixing syntax/grammar/STT slips, filling `<...>` placeholders, wrapping math in `$$...$$` (single backslashes, no `\_`), and styling code identifiers in `Roboto Mono 10 pt #000000 #f1f3f4`.
6. **Bullet-point chat rule:** Simple basic English, directly in chat, subsection heading as inline code, 1–2 bold-led framing bullets, numbered points (`1.`, `2.`, ...), clean LaTeX (`$...$` / `$$...$$` with `\frac{...}{...}`).
7. **`"Create a new chat"` rule:** Load `conversations` skill, inspect latest doc state (`gdocs readonly structure` / `dump-body`), call `ConversationService/CreateConversation` with `$ANTIGRAVITY_PROJECT_ID`, transfer updated context/rules/doc state, and confirm title and ID.
8. **NotebookLM infographic prompt pattern:** Mirror the clean L2 layout — full-width top banner (`THE 3-STAGE ... CURVE`), `DETECTOR INPUT REQUIREMENTS` & `HOW THE SCORE & ALARM WORK` top-left, `SYNTHETIC UNIT TESTS` bottom-left, `EXPECTED VS ACTUAL 5-SEED RESULT` dumbbell chart right half, 1-line summary pill. Visual-first, exact curve shapes, no text walls or hallucinated numbers. (Note: `image-generator` / Nano Banana hit HTTP 503 previously; NotebookLM prompts work cleanly.)
9. **Google Docs CLI rules & exact IU formatting specs:**
   - Use `gdocs readonly read` (not `get`). Check open comments before in-place edits (`0` open comments as of 2026-12-26).
   - Always include a clickable Google Doc URL (`https://docs.google.com/document/d/1smRJN05UV-BjfmoqNHTE3luKd9xoSw2aQEUXZDav15Y/edit`) when reading or editing the doc.
   - Do **not** pass `--alt-title` to `gdocs mutate insert-image-from-file` (it raises a suggestion-mode error in this build, though the image still inserts; always verify via `dump-body` before retrying).
   - Never pass non-unique strings to `style-text`.
   - `NORMAL_TEXT` spec: `Arial 11 pt`, `#000000`, `JUSTIFIED`, `lineSpacing: 150`, `spaceAbove: 0 PT`, `spaceBelow: 6 PT`.
   - Inline code badge spec: `Roboto Mono 10 pt`, `#000000`, background `#f1f3f4`.
   - **`3.4.2` predictor layout (exact match across `L2 Norm`, `Weight-PCA`, `HTSR Alpha`):**
     - Numbered item (`kix.jkp5o3a7k5n2`, `DECIMAL`): bold, `indentStart: 36 PT`, `indentFirstLine: 18 PT`, `JUSTIFIED`, `lineSpacing: 150`, `spaceBelow: 6 PT`.
     - 3 nested solid-disc bullets (`●`, `BULLET_DISC_CIRCLE_SQUARE`): `indentStart: 72 PT`, `indentFirstLine: 54 PT`, `JUSTIFIED`, `lineSpacing: 150`, `spaceBelow: 6 PT`, bold lead-in headings.
     - Figure caption (`Fig. N ...`): bold `Arial 11 pt #000000`, `START`, `lineSpacing: 150`, `spaceAbove: 12 PT`, `spaceBelow: 6 PT`, zero indents.
     - Figure image: `CENTER`, `lineSpacing: 150`, `spaceAbove: 0 PT`, `spaceBelow: 0 PT`, full content width `481.89 pt` (DIN A4, `2.00 cm` margins).
     - Figure `Source:` line: plain `Arial 10 pt #595959`, `JUSTIFIED`, `lineSpacing: 100`, `spaceAbove: 4 PT`, `spaceBelow: 6 PT`, `indentStart == indentFirstLine == indentEnd == 18 PT`.
10. **Git commits:** Never blindly `git add .` when asked to commit a specific file. Check `git status` before and after committing. (Note: `AGENTS.md` Section 9–10 mentions updating `context.md`, which is overridden by Section 0 exclusion unless the user explicitly overrides Section 0.)

---

## 4. Shared Substrate & Verified Experiment Sources

- **Config:** `06_Code/configs/nanda_unified.yaml`
  - Task: `(a + b) mod 113`, `vocab_size = 114`, `equals_token_id = 113`, sequence `a b =`, `train_fraction = 0.3` (30/70 random split).
  - Model (`06_Code/src/models/transformer_four_head.py`): 1-layer, 4-head Transformer, `d_model = 128`, `head_dim = 32`, `d_mlp = 512`, ReLU, no `LayerNorm`, untied embeddings, **learned** positional embeddings, no attention/embedding/unembedding bias, MLP biases `mlp_in.bias` (`512`) and `mlp_out.bias` (`128`) initialized to zeros.
  - Init: `randn / sqrt(d_model)` for all matrices except `output_head` (`randn / sqrt(d_vocab)`).
  - Optimizer: decoupled `AdamW`, `lr = 0.001`, `weight_decay = 1.0`, `betas = [0.9, 0.98]`, full-batch, `warmup_steps = 10`, `40,000` epochs.
  - Grok threshold (primary): `test accuracy > 0.99` (secondary reported: `0.90`, `0.95`).
  - Lead rule: `P_i < 0.8 * G_i` (secondary sweep: `0.7`, `0.9`, and `P_i < G_i - 100`).
- **7 `nn.Linear` matrices analysed by both `Weight-PCA` and `HTSR Alpha` (`LAYER_NAMES`):**
  - `query`, `key`, `value`, `attn_out`: `128 × 128`
  - `mlp_in`: `512 × 128`
  - `mlp_out`: `128 × 512` (transposed to `512 × 128` inside HTSR Alpha so `N ≥ M`)
  - `output_head`: `114 × 128` (transposed to `128 × 114` inside HTSR Alpha so `N ≥ M`)
  - Skipped: `token_embedding` (`nn.Embedding`, `114 × 128`), `position_embedding` (`nn.Embedding`, `3 × 128`), `mlp_in.bias` (`512`), `mlp_out.bias` (`128`), training/test data, activations, gradients.
- **Validity gate & SI code:** `06_Code/src/quality_score.py` and `06_Code/scripts/analyze_nanda_unified.py` (`n_firing >= 4`, `lead_frac >= 0.8`, Spearman `rho >= 0.9`, `mean_rel_lead` in `[0.05, 0.90]`).
- **Main 5-seed verdicts:** `08_Experiments/results/results_per_nanda_power/analysis/frozen_protocol_verdicts.json`
  - `grok_epochs`: Seed 0 = `8,021`, Seed 1 = `8,253`, Seed 2 = `4,094`, Seed 3 = `7,831`, Seed 4 = `6,637`.
  - All 8 predictors: **`FAIL`**, `SI = 0.0` (16 pre-declared rows, `0` exploratory).
- **`lambda = 0` non-grokking control:** `08_Experiments/results/lambda0_benchmark/analysis/lambda0_summary.json`
  - 5 seeds on `(a + b) mod 113`, `weight_decay = 0.0`, `10,000` epochs, `0/5` grokking; 7/8 predictors fire false alarms (only Spectral stays silent).
- **Synthetic calibration plot script:** `06_Code/scripts/plot_all_signal_dependence.py` → `08_Experiments/results/<predictor>_signal_dependence_plot.png`.
- **Important separation:** `3.3.5 Control Experiment` (`run_control_experiment.py`, `controls_results/`) vs `3.4 Synthetic Calibration` (`plot_all_signal_dependence.py`, `06_Code/tests/<predictor>/`).

---

## 5. Verified `Weight-PCA` Audit (Complete in `3.4.2` & `Weight-PCA_Explained.pdf`)

- **Primary PDF:** `04_Literature/Papers/Predictors/Weight-PCA-David Yunis-Approaching Deep Learning through the Spectral Dynamics of Weights.pdf` (Yunis et al., 2024, `arXiv:2408.11804v1`, citing Roy & Vetterli, 2007 for effective rank).
- **Code & plot:** `06_Code/src/predictors/weight_pca.py`, `06_Code/scripts/run_weight_pca_evaluation.py`, `06_Code/tests/weight_pca/test_weight_pca_signal_dependence.py`, `08_Experiments/results/weight_pca_signal_dependence_plot.png`.
- **`exp()` omission (code vs printed Eq. 1 / docstring):** Yunis et al. Eq. (1) (p. 4) and `weight_pca.py`'s docstring omit `exp(...)` (docstring also cites an outdated `log(R)/R` bound). Actual `effective_rank()` computes `np.exp(entropy) / R`, matching Roy & Vetterli (2007) and Yunis Fig. 2(c) (`[0, 1]` scale). Always write `EffRank = e^H` in thesis text.
- **Exact 5-seed stats (`401` checkpoints, `0`–`40,000`, step `100`, CPU `float64` SVD):**
  - Seed 0: start `0.8550`, min `0.1395` at `33,200`, end `0.1483`, `G = 8,021`, lag `+25,179` (`4.14×`).
  - Seed 1: start `0.8555`, min `0.1060` at `40,000`, end `0.1060`, `G = 8,253`, lag `+31,747` (`4.85×`).
  - Seed 2: start `0.8545`, min `0.1346` at `38,400`, end `0.1630`, `G = 4,094`, lag `+34,306` (`9.38×`).
  - Seed 3: start `0.8549`, min `0.1298` at `30,500`, end `0.1486`, `G = 7,831`, lag `+22,669` (`3.89×`).
  - Seed 4: start `0.8543`, min `0.0993` at `23,000`, end `0.1046`, `G = 6,637`, lag `+16,363` (`3.47×`).
  - Verdict: `n_firing = 5`, `lead_frac = 0.0`, `rho = 0.40`, `mean_rel_lead = -4.1451`, `SI = 0.0` (`FAIL`).
- **Synthetic unit tests (`test_weight_pca_signal_dependence.py`, 2 functions):**
  - `test_effective_rank_full_rank`: `np.ones(100)` → `EffRank = 100.0`, `NormEffRank = 1.00` (`PASS`).
  - `test_effective_rank_low_rank`: `sv[0] = 100.0`, rest `0.0` → `EffRank = 1.0`, `NormEffRank = 0.01` (`PASS`).
  - Scope note: tests only `effective_rank()`, not `find_global_minimum_epoch()` or `compute_weight_pca_metrics_for_checkpoint()`.
- **Verified code-vs-paper differences & caveats:**
  1. Substrate: Yunis A.6 (p. 22) uses `(a + b) mod 97`, **sinusoidal** positional encodings, and **3 seeds** (p. 21); Nanda-Unified uses `(a + b) mod 113`, **learned** positional embeddings, and **5 seeds**.
  2. Layers: Yunis Fig. 2(c) (p. 5) plots **6 layers** (`1`–`6`) without listing exact names in Sec. 3 or A.6 (only naming *"the first attention parameter"* in Fig. 2(b) and pairing it with the embedding in Fig. 2(d); A.4 fuses QKV in the larger LM). We analyse 7 `Linear` layers (skipping `nn.Embedding` and 1D biases) to match `HTSR Alpha` and avoid biasing toward any single layer.
  3. High weight decay: Yunis (p. 6) states that with **high weight decay**, smaller singular values shrink toward zero (without weight decay they do not), and all 6 plotted layers drop to lower rank.
  4. Logging omission: `compute_weight_pca_metrics_for_checkpoint()` returns per-layer lists (`layer_eff_rank`, `layer_norm_eff_rank`, `layer_rank`), but `run_weight_pca_evaluation.py` saves only the 7-layer mean (`norm_eff_rank_history`). This was a minimal-logging omission (not a theoretical/hardware limit); per-layer early collapse cannot be ruled out from stored JSON alone.
  5. Other paper signals (SV evolution Fig. 2b, consecutive-layer alignment Eq. 3 Fig. 2d) are omitted because the frozen benchmark requires one scalar time series and one `P_i` per predictor and seed.
  6. Co-occurrence: Paper describes low-rank collapse as *co-occurring* with test loss drop, with no threshold or firing rule.

---

## 6. Verified `HTSR Alpha` Audit (Complete in `3.4.2` & `HTSR-Alpha_Explained.pdf`)

- **Primary PDFs:**
  - `04_Literature/Papers/Predictors/HTSR Alpha-Hari K. Prakash-Grokking and Generalization Collapse, Insights from HTSR Theory.pdf` (Prakash & Martin, 2025, `arXiv:2506.04434v1`).
  - `04_Literature/Papers/Predictors/HTSR Alpha-Charles H. Martin-Predicting Trends in the Quality of State-of-the-Art Neural Networks without Access to Training or Testing Data.pdf` (Martin, Peng, & Mahoney, 2021, *Nature Communications* 12:4122).
  - Also cited inside `htsr_alpha.py`: Martin & Mahoney (2021, JMLR 22(165), 1–73) and Clauset, Shalizi, & Newman (2009, *SIAM Review*).
- **Code & plot:** `06_Code/src/predictors/htsr_alpha.py`, `06_Code/scripts/run_htsr_evaluation.py`, `06_Code/tests/htsr/test_htsr_signal_dependence.py`, `08_Experiments/results/htsr_signal_dependence_plot.png`.
- **Method:** For each of the 7 `nn.Linear` matrices (CPU `float64`, transposed if `n < m` so `N ≥ M`), extract singular values via `torch.linalg.svdvals(W)`, compute eigenvalues of `X = W^T W / N` as `λ_i = σ_i^2 / N`, fit power-law tail via `powerlaw.Fit(evals, xmin=None)` (MLE `α` + minimum KS distance `D` for `x_min`, no hand-picked cutoff or log-log regression), average across 7 layers with `np.nanmean`.
- **Exact 5-seed stats (`401` checkpoints, `0`–`40,000`, step `100`, `0` `NaN` fits across all `2,005` scores):**
  - Seed 0: start `2.7026`, first `< 2.0` at `500` (`1.9836`), at `8,000`: `1.4316`, min `1.2231` at `31,100`, end `1.2263`, `G = 8,021`, lag `+23,079` (`3.88×`).
  - Seed 1: start `2.7157`, first `< 2.0` at `600` (`1.9662`), min `1.2189` at `17,300`, end `1.2499`, `G = 8,253`, lag `+9,047` (`2.10×`).
  - Seed 2: start `2.5645`, first `< 2.0` at `1,000` (`1.9688`), min `1.2006` at `17,600`, end `1.2518`, `G = 4,094`, lag `+13,506` (`4.30×`).
  - Seed 3: start `2.8686`, first `< 2.0` at `900` (`1.9915`), min `1.2243` at `16,000`, end `1.2614`, `G = 7,831`, lag `+8,169` (`2.04×`).
  - Seed 4: start `2.7244`, first `< 2.0` at `400` (`1.9786`), min `1.2187` at `28,700`, end `1.2322`, `G = 6,637`, lag `+22,063` (`4.32×`).
  - Verdict: `n_firing = 5/5`, `lead_frac = 0.0`, `rho = -0.10`, `mean_rel_lead = -2.3280`, `SI = 0.0` (`FAIL`).
- **`lambda = 0` control (`weight_decay = 0.0`, `10,000` epochs, `0/5` grokking):**
  - `alpha_min_epoch` still fires on all 5 seeds: Seed 0 = `1,100` (`2.1665`), Seed 1 = `5,100` (`2.2622`), Seed 2 = `4,100` (`2.2298`), Seed 3 = `900` (`2.2359`), Seed 4 = `1,200` (`2.1077`).
- **Synthetic unit tests (`test_htsr_signal_dependence.py`, 2 functions):**
  - `test_injected_powerlaw_alpha`: `10,000` samples (`rng = default_rng(42)`, true `α = 2.0`, `x_min = 1.0`) → `α̂ = 2.006` (err `0.006`), `x_min = 1.000`, KS `D = 0.0051`, `n_tail = 10,000` (`PASS`).
  - `test_featureless_null`: `5,000` samples from `|N(10, 1)|` (`rng = default_rng(42)`) → `α̂ = 3.000` (borderline `>= 3.0 - 1e-5`), `x_min = 6.86`, KS `D = 0.3043` (~60× worse fit), `n_tail = 4,999` (`PASS`).
  - Scope note: tests only `fit_powerlaw_alpha()`, not `compute_htsr_metrics_for_checkpoint()` or `np.nanargmin`.
- **Verified caveats & differences vs Prakash & Martin (2025):**
  1. Logging omission: `compute_htsr_metrics_for_checkpoint()` returns per-layer `layer_alpha`, `layer_xmin`, `layer_D`, `layer_lmax`, `layer_ntail`, but `run_htsr_evaluation.py` discards them and saves only `alpha_history` (7-layer mean).
  2. Small matrices: Each layer has only `114` or `128` eigenvalues, making power-law tail fitting noisier than on deeper networks.
  3. Omitted diagnostic: Separate *correlation traps* diagnostic (Prakash & Martin, 2025, pp. 4–5) is not included in the mean-`α` score.
  4. Different substrate/behaviour: Prakash & Martin used a 3-layer MNIST MLP (1k samples, mostly `WD = 0`), where random-like layers start at `α >= 5`, `α ≈ 2` marks good generalisation, and `α < 2` warns of *anti-grokking*. Our 1-layer Transformer starts at `2.56–2.87`, crosses below `2.0` at epochs `400–1,000` (pre-grokking), and stays near `1.20–1.26` while remaining grokked.

---

## 7. Current State of the Google Doc (`602` Elements)

- **Page Setup:** DIN A4, `2.00 cm` margins on all 4 sides. All 26 image `Source:` lines (`Fig. 1`–`Fig. 26`) formatted identically.
- **Front Matter & Lists:** `Abstract` ~390 words (3 paragraphs); `List of Figures` stops at `Fig. 14` (needs `Fig. 15`–`Fig. 26`+ added later).
- **Chapter 1 (`1.1`–`1.4`):** `1.` & `1.1` done (`"this paper"` → `"this thesis"` pending in `1.1.3`); `1.2`–`1.4` drafted, pending review.
- **Chapter 2 (`2.1`–`2.3`, `Fig. 1`–`Fig. 13`):** `2.2`, `2.2.2`–`2.2.4`, `2.3` done; `2.1` & `2.2.1` pending review.
- **Chapter 3:**
  - `3.` & `3.1` (`3.1.1`–`3.1.4`): done.
  - `3.2` intro done; `3.2.1`–`3.2.8` drafted (`Fig. 14`–`Fig. 21`). **Open fix:** `3.2.2 Dropout` body holds duplicated L2 Norm text — must be replaced with Dropout's actual operationalization.
  - `3.3.1` formatted; `3.3.2`–`3.3.5` drafted (includes `Fig. 22` Google Gemini 2026 & `Fig. 23` OpenAI ChatGPT 2026); pending `"edit"` pass. Add **OpenAI (`ChatGPT`)** to `References` for `Fig. 23`.
  - `3.4` intro & `3.4.1`: drafted, pending `"edit"` pass.
  - **`3.4.2 Weight-Space Predictors: L2 Norm, Weight-PCA, and HTSR Alpha` (COMPLETE — elements `508`–`531`):**
    - `508`–`509`: heading + intro.
    - `510`–`516`: **`1. L2 Norm` + `Fig. 24`** (COMPLETE).
    - `517`–`523`: **`2. Weight-PCA` + `Fig. 25`** (COMPLETE — user's exact curated paraphrase, 3 bold nested `●` bullets, `$$...$$` restored, `weight_pca_signal_dependence_plot.png` inserted at `481.89 × 185.0 pt`, `Source:` line formatted).
    - `525`–`531`: **`3. HTSR Alpha` + `Fig. 26`** (COMPLETE — user's exact curated paraphrase, 3 bold nested `●` bullets, `$$...$$` restored, auto-links stripped, `correlation pits` → `correlation traps`, `htsr_signal_dependence_plot.png` inserted, `Source:` line formatted). *(Pending user click on Auto-LaTeX Equations for the newly placed `$$...$$` expressions in `Weight-PCA` and `HTSR Alpha`.)*
  - **`3.4.3 Activation, Perturbation, and Information Predictors: Dropout, AGE, and Higher-MI`** (element `532`): heading intact, body empty — **NEXT UP**.
  - **`3.4.4 Kernel Alignment and Loss-Landscape Predictors: Spectral and Commutator Defect`** (element `534`): heading intact, body empty.
- **Chapters 4–6 (`4.1`–`4.4`, `5.1`–`5.3`, `6.1`–`6.2`):** Headings intact, body empty.
- **`References`:** 17 IU-formatted entries; needs `OpenAI` (`ChatGPT`) added + 1-to-1 citation check.
- **`Appendix B`:** Drafted (minor earlier Auto-LaTeX glitches on `n_{firing} \ge 4` and `lead\_frac \ge 0.8`). `Appendix A`, `C`, `D`, and `Declaration of Authenticity`: empty.
- **Post-Export Task:** Mixed uppercase Roman front-matter + Arabic main-text/appendices pagination in `.docx`.

---

## 8. Pending Work & Next Steps

1. Draft **`3.4.3`** (`Dropout`, `AGE`, `Higher-MI`) — plus plain-English PDF guides if requested.
2. Draft **`3.4.4`** (`Spectral`, `Commutator Defect`).
3. Run `"edit"` pass on `3.4`, `3.4.1`, and `3.3.2`–`3.3.5` when asked.
4. Fix **`3.2.2 Dropout`** duplicated L2 Norm text.
5. Add **OpenAI (`ChatGPT`)** to `References` for `Fig. 23` and verify 1-to-1 citations.
6. Draft **Chapters 4–6**.
7. Update **`List of Figures`** (`Fig. 15`–`Fig. 26`+).
8. Polish `1.1.3` (`"this paper"` → `"this thesis"`), `1.2`–`1.4`, `2.1`, `2.2.1`, and `Appendix B`.
9. Apply mixed Roman/Arabic pagination after `.docx` export.
