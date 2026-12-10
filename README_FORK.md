# Guida al fork `ciccio42/lerobot`

Questo è un fork di [huggingface/lerobot](https://github.com/huggingface/lerobot) usato per il progetto
**Interleaved-WAM**: policy VLA/WAM con prompt interleaved immagine-testo, valutate su LIBERO, LIBERO-PRO e
LIBERO-Plus. Il resto della documentazione di lerobot (`README.md`, `docs/`) vale invariato; qui c'è solo ciò che
il fork aggiunge e come usarlo sul cluster.

Indice:
1. [Cosa aggiunge il fork](#1-cosa-aggiunge-il-fork)
2. [Repository e cartelle collegate](#2-repository-e-cartelle-collegate)
3. [Installazione](#3-installazione)
4. [Cluster SLURM](#4-cluster-slurm)
5. [Primo test](#5-primo-test-2-episodi)
6. [Valutare i modelli](#6-valutare-i-modelli)
7. [Addestrare π0 su LIBERO (testo e interleaved)](#7-addestrare-π0-su-libero-testo-e-interleaved)
8. [Dove finiscono risultati e analisi](#8-dove-finiscono-risultati-e-analisi)
9. [Problemi noti](#9-problemi-noti)

---

## 1. Cosa aggiunge il fork

| Cosa | Dove |
|---|---|
| **π0 con prompt interleaved**: le parole che indicano gli oggetti sono sostituite da crop delle immagini degli oggetti (stile Interleave-VLA) | `src/lerobot/policies/pi0/interleave.py`, opzione `PI0Config.interleave` |
| **Ablazione della camera sul gripper** (wrist): rimuove `observation.images.image2` dagli input della policy | variabile `LEROBOT_DROP_INPUT_FEATURES` in `src/lerobot/policies/factory.py` |
| **Client per Cosmos-Policy**: la policy gira in un server separato, nel suo ambiente conda, e lerobot la interroga via HTTP | `src/lerobot/policies/cosmos_remote/`, `run_eval_scripts/cosmos_server.sh` |
| **Valutazione su LIBERO-PRO e LIBERO-Plus** con orchestratori che dividono il lavoro in molti job SLURM | `run_eval_scripts/run_libero_{pro,plus}{,_all}.sh` |
| **Salvataggio di una traiettoria per episodio** (pickle), da cui si calcolano i risultati anche per run interrotte | `src/lerobot/scripts/lerobot_eval.py` (`LEROBOT_EVAL_SAVE_TRAJ=1`) |
| **Script di training** (π0 su LIBERO; π0.5, VLA-JEPA e MolmoAct2 su UR5e) | `run_train_scripts/` |
| VLA-JEPA condizionato da dimostrazioni video | `src/lerobot/policies/vla_jepa/`, `VLA_JEPA_VIDEO_CONDITIONING.md` |

## 2. Repository e cartelle collegate

Sul cluster tutto si trova sotto `/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/`. Gli script usano **percorsi
assoluti** che puntano lì: se lavori con una tua copia, cerca `/mnt/beegfs/frosa` negli script che usi e
aggiorna i percorsi (`grep -rn /mnt/beegfs/frosa run_eval_scripts run_train_scripts`).

| Percorso (sotto `repo/`) | Cos'è |
|---|---|
| `lerobot/lerobot/` | **questa repository** |
| `LIBERO/` | fork `ciccio42/LIBERO`, installato in modalità editable nell'ambiente `lerobot` |
| `LIBERO-PRO/LIBERO-PRO/` | codice di [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO); le suite perturbate pre-generate vengono da HF |
| `LIBERO-plus/` | codice di [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) |
| `lerobot/libero_pro_overlay/`, `lerobot/libero_plus_overlay/` | **overlay** (dettagli e ricostruzione nella sezione 3.5): fanno puntare `import libero` a LIBERO-PRO o a LIBERO-plus, senza modificare l'ambiente. Contengono `libero/__init__.py` (redirect), `config*/config.yaml` (percorsi di bddl, init state e asset) e `data/` (unione, tramite symlink, dei file del repo e di quelli HF) |
| `mujoco_render_study/overlays/py312_mj_3.3.2/` | MuJoCo 3.3.2, usato per il rendering in valutazione: con MuJoCo ≥ 3.3.3 LIBERO viene renderizzato più scuro dei dati di training |
| `cosmos-policy/` | [NVlabs/cosmos-policy](https://github.com/NVlabs/cosmos-policy) più il server `cosmos_policy/experiments/robot/libero/libero_policy_server.py` |
| `interleaved-wam/` | progetto e paper: spec dei task e crop per i prompt interleaved (`interleave_libero/`), analisi (`analysis/`), immagini delle scene (`assets/`) |

## 3. Installazione

### 3.1 Ambiente `lerobot`

Esiste già (`/mnt/beegfs/frosa/.conda/envs/lerobot`, Python 3.12, torch 2.11, mujoco 3.8, robosuite 1.4).
**Non installare pacchetti in ambienti esistenti**: se ti servono altre dipendenze, crea un tuo ambiente.
Per ricrearlo da zero:

```bash
conda create -n lerobot_<nome> python=3.12 -y
conda activate lerobot_<nome>
cd /mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot

# lerobot con l'extra LIBERO. CMAKE_POLICY_VERSION_MINIMUM serve a compilare egl_probe con CMake >= 4.
PATH="$CONDA_PREFIX/bin:$PATH" CMAKE_POLICY_VERSION_MINIMUM=3.5 \
  pip install --no-build-isolation -e ".[libero]"

# LIBERO del fork (stessa API di hf-libero), in modalità editable
pip install -e /mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/LIBERO
```

Note:
- **MuJoCo deve restare < 3.9**: robosuite 1.4 usa `data.qM`, che non esiste più nelle versioni successive.
  L'extra `[libero]` rispetta già questo vincolo, quindi non aggiornare `mujoco` a mano.
- Per una policy aggiuntiva, controlla gli extra in `pyproject.toml` (es. `pip install -e ".[pi]"`).
- Negli script usa sempre il **percorso assoluto** del python dell'ambiente
  (`/mnt/beegfs/frosa/.conda/envs/lerobot/bin/python`): da `nohup`, `conda activate` non è affidabile.

### 3.2 Hugging Face

- La cache dei modelli è `HF_HOME=/mnt/beegfs/frosa/checkpoint_save_folder/checkpoint_save_folder`; gli script la
  impostano da soli. Molti script girano con `HF_HUB_OFFLINE=1`, quindi i modelli devono essere già in cache.
- Alcuni modelli base sono gated (es. `google/paligemma-3b-pt-224`): fai `huggingface-cli login` e controlla
  che il token sia in `${HF_HOME}/token`.

### 3.3 Ambiente per Cosmos-Policy (solo se valuti Cosmos)

Cosmos usa un ambiente separato, `cosmos_policy_libero`, e gira come server; non va installato in `lerobot`.
Lo avvia `run_eval_scripts/cosmos_server.sh`, quindi non devi lanciarlo tu.

### 3.4 Rendering headless

Sul cluster si usa `MUJOCO_GL=egl` (impostato dagli script). Sul tuo PC, senza GPU, puoi provare `MUJOCO_GL=osmesa`
o `glfw`.

### 3.5 Overlay: LIBERO-PRO, LIBERO-Plus e MuJoCo 3.3.2

LIBERO-PRO e LIBERO-Plus sono due fork di LIBERO che si importano entrambi come `import libero`, ed entrambi
sono in conflitto con il `libero` installato nell'ambiente `lerobot`. Anche MuJoCo serve in una versione diversa
da quella dell'ambiente. Per non installare nulla nell'ambiente si usano gli **overlay**: cartelle messe in testa a
`PYTHONPATH`, più una cartella di configurazione passata con `LIBERO_CONFIG_PATH`. Gli script di valutazione li
attivano da soli; non servono `pip install` né `conda activate`.

#### Come sono fatti

| Overlay | Contenuto | Attivato da |
|---|---|---|
| `libero_pro_overlay/` | `libero/__init__.py`: una sola riga, `__path__ = [".../LIBERO-PRO/LIBERO-PRO/libero"]`, così `import libero` carica LIBERO-PRO | `run_libero_pro.sh`: `PYTHONPATH=<overlay>:<mujoco 3.3.2>` |
| | `data/bddl_files/<suite>`, `data/init_files/<suite>`: symlink che uniscono le 52 suite del repo LIBERO-PRO (originali e `libero_object_temp_*`) e le 16 suite perturbate pre-generate del dataset HF `zhouxueyang/LIBERO-Pro` (`*_swap`, `*_object`, `*_task`, `*_lan`) | |
| | `config/config.yaml`: percorsi di LIBERO (`bddl_files`, `init_states`, `assets`…) che puntano a `data/` | `LIBERO_CONFIG_PATH=<overlay>/config` |
| | `temp_<lvl>/` e `config_temp_<lvl>/` (`lvl` = x0.1…y0.5): la posizione graduata usa sempre il nome di suite `libero_object_temp`. Per ogni livello c'è un config in cui quel nome punta alla cartella del livello | `SUITE=libero_object_temp_x0.3` → `LIBERO_CONFIG_PATH=<overlay>/config_temp_x0.3` |
| `libero_plus_overlay/` | `libero/__init__.py` → `LIBERO-plus/libero` (in LIBERO-plus `libero` è un namespace package, senza `__init__.py`: senza overlay vincerebbe il `libero` dell'ambiente) | `run_libero_plus.sh`: `PYTHONPATH=<overlay>:<overlay>/site` |
| | `config/config.yaml` → percorsi del repo LIBERO-plus | `LIBERO_CONFIG_PATH=<overlay>/config` |
| | `site/`: `scikit-image` e `lazy_loader`, che servono a LIBERO-plus e mancano nell'ambiente | |
| `mujoco_render_study/overlays/py312_mj_3.3.2/` | il pacchetto `mujoco==3.3.2`. Con MuJoCo ≥ 3.3.3 le scene LIBERO vengono renderizzate più scure dei dati di training e le policy rendono meno | `run_libero_pro.sh` (`MJ_OVERLAY=""` per usare il MuJoCo 3.8 dell'ambiente) |

Sul cluster gli overlay esistono già in `repo/lerobot/libero_pro_overlay`, `repo/lerobot/libero_plus_overlay` e
`repo/mujoco_render_study/overlays/py312_mj_3.3.2`.

#### Ricostruirli (altra macchina o altri percorsi)

```bash
ROOT=/percorso/repo          # conterrà LIBERO-PRO/ e LIBERO-plus/
git clone https://github.com/Zxy-MLlab/LIBERO-PRO $ROOT/LIBERO-PRO/LIBERO-PRO
huggingface-cli download zhouxueyang/LIBERO-Pro --repo-type dataset --cache-dir $ROOT/LIBERO-PRO
git clone https://github.com/sylvestf/LIBERO-plus $ROOT/LIBERO-plus    # + i suoi asset, vedi il README di LIBERO-plus

cd run_eval_scripts
ROOT=$ROOT OUT=$ROOT/lerobot MJ_DIR=$ROOT/mujoco_render_study/overlays \
PY=/percorso/env/lerobot/bin/python ./setup_overlays.sh
```

Lo script non sovrascrive overlay esistenti (usa `FORCE=1` per farlo), e con `SKIP_PIP=1` salta `site/` e MuJoCo.
Se cambi `OUT` o `MJ_DIR`, aggiorna `OVERLAY` e `MJ_OVERLAY` in `run_libero_pro.sh` e `OVERLAY` in
`run_libero_plus.sh`.

Verifica:

```bash
O=$ROOT/lerobot/libero_pro_overlay
PYTHONPATH=$O LIBERO_CONFIG_PATH=$O/config python -c \
  "from libero.libero import benchmark; print(benchmark.get_benchmark_dict()['libero_object_swap']().get_task(0).name)"
# -> pick_up_the_alphabet_soup_and_place_it_in_the_basket
```

#### Modifiche locali ai repository dei benchmark

- **LIBERO-plus**, `libero/libero/envs/env_wrapper.py`: la perturbazione *fog* aveva due bug. Il primo è `np.float_`,
  rimosso in NumPy 2 (ora `np.float64`). Il secondo è la dimensione della mappa del rumore, che era fissa a 256 e ora
  è la potenza di 2 ≥ della risoluzione. Se cloni di nuovo il repo, riapplica le due modifiche (vedi i file
  `.bak_npfloat`/`.bak_fogsize` accanto a quello originale sul cluster).
- **LIBERO-PRO**: nessuna modifica al codice. Le istruzioni di `*_task` e `*_lan` si leggono dal BDDL grazie a
  `LIBERO_LANGUAGE_FROM_BDDL=1` (lo imposta `run_libero_pro.sh`, implementato in `src/lerobot/envs/libero.py`).

## 4. Cluster SLURM

- Account `did_robot_learning_359`. Partizione **`aiq`** (ainode01-02, 8×H100 ciascuno), QOS
  `did_robot_learning_359_aiq_qos`. Gli script hanno già questi header.
- **Walltime massimo: 7 h** (gli script usano 6:50). Un job con più tempo resta in coda per sempre.
- **Massimo 10 job sottomessi per utente** (in esecuzione + in coda). Per questo gli orchestratori sottomettono
  i job man mano e tengono libero qualche posto (`RESERVE`).
- Gli orchestratori sono script bash che girano sul **login node** con `nohup setsid ... &`. Sono legati al login
  node su cui li avvii, quindi annotati quale (`hostname`).
- Per seguire i job: `squeue -u $USER`; `sacct -j <id> -o JobID,State,Elapsed,NodeList`.

## 5. Primo test (2 episodi)

Valuta il π0 di riferimento di lerobot su un task di LIBERO-Spatial, 2 episodi:

```bash
cd /mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot/run_eval_scripts
MODEL=pi0_nas5 SUITE=libero_spatial TASK_IDS="[0]" N_EPISODES=2 \
  OUTPUT_DIR=$PWD/../eval_logs/prova_pi0 \
  sbatch --job-name=prova_pi0 --output=../eval_logs/prova_pi0_%j.out run_libero_pro.sh
```

Nel log, alla fine, cerca `Success rate ... (x/2 episodes)`. I video e i pickle degli episodi finiscono in
`eval_logs/prova_pi0/`.

## 6. Valutare i modelli

### 6.1 Modelli disponibili (`MODEL=`)

| `MODEL` | Checkpoint | Note |
|---|---|---|
| `pi0`, `pi0_nas5` | `lerobot/pi0_libero_finetuned_v044` | `_nas5`: ripianifica ogni 5 passi (protocollo openpi) |
| `pi05`, `pi05_nas5` | `lerobot/pi05_libero_finetuned_v044` | π0.5 |
| `vla_jepa` | `lerobot/VLA-JEPA-LIBERO` | WAM con world model latente V-JEPA 2 |
| `molmoact2` | `allenai/MolmoAct2-LIBERO-LeRobot` (copia locale con il config ripulito, sezione 9) | |
| `cosmos` | `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` | via server (sezione 3.3), rendering a 256 px |
| `lpi0_<tag>` | nostri fine-tune di π0 (sezione 7), **richiede `POLICY_PATH`** | ripianifica ogni 5 passi |

Per i modelli `lpi0_*` senza camera-gripper aggiungi `LEROBOT_DROP_INPUT_FEATURES=observation.images.image2`;
per quelli interleaved, le variabili `LEROBOT_INTERLEAVE_*` (sezione 7.2).

### 6.2 LIBERO classico

Le 4 suite standard (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) si valutano con lo stesso
script di LIBERO-PRO (`run_libero_pro.sh`, `SUITE=libero_spatial` ecc.), 50 episodi per task, con MuJoCo 3.3.2.
Gli script `run_libero_{pi0,pi05,pi0fast,molmoact2,vla_jepa}.sh` sono quelli usati all'inizio, con 10 episodi per
task; sono documentati in `run_eval_scripts/README.md`.

### 6.3 LIBERO-PRO

```bash
# una suite (o alcuni task) per un modello
MODEL=vla_jepa SUITE=libero_object_swap TASK_IDS="[0,1]" sbatch run_libero_pro.sh

# tutte le suite, in job da 2 task, sottomessi man mano (orchestratore sul login node)
MODELS=vla_jepa nohup setsid ./run_libero_pro_all.sh >> ../eval_logs/libero_pro/orchestrator_vla_jepa.log 2>&1 &
# solo alcune suite
SUITES="libero_object_swap libero_object_task" MODELS=vla_jepa nohup setsid ./run_libero_pro_all.sh >> ... &
```

Suite: `libero_{spatial,object,goal,10}` (originali), `..._swap` (oggetti in posizioni scambiate), `..._task`
(task nuovi), `..._object` (oggetti di aspetto diverso), `..._lan` (parafrasi dell'istruzione),
`libero_object_temp_{x,y}{0.1..0.5}` (spostamento graduale della posizione).
Per `_task` e `_lan` l'istruzione si legge dal BDDL; per le altre suite resta quella di training.

Per calcolare i risultati (dai pickle, funziona anche con run parziali):

```bash
/mnt/beegfs/frosa/.conda/envs/lerobot/bin/python compute_libero_pro.py --model vla_jepa --md ../eval_logs/libero_pro/results_vla_jepa.md
```

### 6.4 LIBERO-Plus

10.030 varianti, 1 episodio ciascuna, divise in shard:

```bash
MODEL=pi05_nas5 SUITE=libero_spatial TASK_START=0 TASK_END=150 sbatch run_libero_plus.sh
MODELS=pi05_nas5 nohup setsid ./run_libero_plus_all.sh >> ../eval_logs/libero_plus/orchestrator_pi05_nas5.log 2>&1 &

# risultati per suite, dimensione di perturbazione e livello di difficoltà
O=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/libero_plus_overlay
PYTHONPATH=$O:$O/site LIBERO_CONFIG_PATH=$O/config /mnt/beegfs/frosa/.conda/envs/lerobot/bin/python compute_libero_plus.py
```

### 6.5 Code di priorità

`robustness_priority.sh` lancia tutti gli orchestratori LIBERO-PRO per i modelli del paper in tre fasi:
1. LIBERO e PRO swap/task/object/posizione;
2. PRO lan;
3. LIBERO-Plus.

Il log è in `eval_logs/robustness_queue.log`.

## 7. Addestrare π0 su LIBERO (testo e interleaved)

### 7.1 Training

`run_train_scripts/train_libero_pi0.sh`: π0 da `lerobot/pi0_base`, ricetta openpi (`pi0_libero`): batch 32 su 4 GPU,
30k step, lr 2.5e-5 cosine, chunk 50. Dataset: `HuggingFaceVLA/libero` (lo scarica `download_pi0_libero.py`).

```bash
cd /mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot
VARIANT=wrist              sbatch --job-name=libero_pi0_wrist              run_train_scripts/train_libero_pi0.sh  # L1
VARIANT=nowrist            sbatch --job-name=libero_pi0_nowrist            run_train_scripts/train_libero_pi0.sh  # L2
VARIANT=interleave_wrist   sbatch --job-name=libero_pi0_interleave_wrist   run_train_scripts/train_libero_pi0.sh  # LI1
VARIANT=interleave_nowrist sbatch --job-name=libero_pi0_interleave_nowrist run_train_scripts/train_libero_pi0.sh  # LI2
# smoke test: STEPS=40 SAVE_FREQ=40 OUTPUT_DIR=outputs/smoke_... --time=01:30:00
```

- Il job **si risottomette da solo** prima delle 7 h e riprende dall'ultimo checkpoint. Quando il training è
  finito crea `outputs/libero_pi0_<variant>/TRAINING_DONE`.
- I checkpoint, ogni 5000 step, sono in `outputs/libero_pi0_<variant>/checkpoints/<step>/pretrained_model`.
- Valutazione automatica a fine training: `run_eval_scripts/libero_pi0_after_train.sh <variant>`, lanciato con
  `nohup setsid`. Valuta il 30k a 50 episodi per task e i checkpoint 10k e 20k a 10 episodi.

### 7.2 Prompt interleaved

La policy sostituisce ogni referente del template con una crop; vedi la docstring di
`src/lerobot/policies/pi0/interleave.py`. Le spec dei task e le crop sono in
`repo/interleaved-wam/interleave_libero/` (`build_task_specs.py`, `render_crops.py`). Le variabili da impostare:

```bash
IL=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/interleaved-wam/interleave_libero
export LEROBOT_INTERLEAVE_SPECS=$IL/specs/libero_base_specs.json,$IL/specs/libero_pro_specs.json
export LEROBOT_INTERLEAVE_CROPS=$IL/crops/libero_all     # crop delle 4 suite base e delle 16 suite PRO
export LEROBOT_INTERLEAVE_OFFSET=25                      # in eval: crop presa da un altro stato iniziale
```

Esempio: LI1 su object_swap.

```bash
MODEL=lpi0_interleave_wrist_030000 \
POLICY_PATH=$PWD/../outputs/libero_pi0_interleave_wrist/checkpoints/030000/pretrained_model \
SUITE=libero_object_swap TASK_IDS="[0,1]" sbatch run_libero_pro.sh
```

## 8. Dove finiscono risultati e analisi

Le cartelle seguenti non sono versionate (vedi `.gitignore`):

| Cartella | Contenuto |
|---|---|
| `outputs/` | checkpoint dei training |
| `eval_logs/libero_pro/<model>/<suite>_mj_3.3.2_<tag>/` | output di valutazione: `eval_info.json`, video, `trajectories/*.pkl` |
| `eval_logs/libero_pro/slurm/`, `eval_logs/libero_plus/slurm/` | log dei job di valutazione |
| `eval_logs/libero_pro/orchestrator_<model>.log` | cosa ha sottomesso ogni orchestratore |
| `slurm_logs/` | log dei job di training |
| `_local_archive/` | backup di file modificati e script dismessi |

Le analisi scritte, cioè tabelle e conclusioni per esperimento, sono nel progetto del paper:
`repo/interleaved-wam/analysis/` (indice in `analysis/README.md`). Le più utili per partire sono
`analysis/pi0_libero_interleave/SUMMARY.md` e `analysis/robustness_libero_pro_plus/SUMMARY.md`.

## 9. Problemi noti

- **GPU con indice 6 su aiq**: le valutazioni vanno in abort nel rendering EGL (`read_pixels`). Gli script
  `run_libero_{pro,plus}.sh` lo gestiscono da soli: il job si risottomette e lascia la GPU 6. Puoi disattivare
  questo comportamento con `SKIP_GPU6=0`. Ogni job scrive nel log nodo e GPU (`node ... GPU IDX:n`).
- **Abort occasionali**: lo script rilancia `lerobot_eval` fino a 3 volte se muore per un segnale, e con
  `PYTHONFAULTHANDLER=1` nel log c'è lo stack Python.
- **MolmoAct2**: il `config.json` su HF ha campi che il codice attuale non accetta più. Si usa la copia locale
  `/mnt/beegfs/frosa/checkpoint_save_folder/checkpoint_save_folder/molmoact2_libero_local`, con il config ripulito
  e i pesi collegati con symlink.
- **LIBERO-PRO `libero_object_temp_y0.5`**: i task 1 e 8 non si caricano (bug del benchmark), quindi si riportano
  8 task su 10.
- **LIBERO-Plus, perturbazione "fog"**: due bug corretti nel codice di LIBERO-plus (sezione 3.5): `np.float_` e dimensione
  della mappa, in `LIBERO-plus/libero/libero/envs/env_wrapper.py`.
- **`env` nel PATH**: `~/.local/bin/env` di frosa non è eseguibile; negli script usa `/usr/bin/env`.
- **`gpuq`**: dal 06/12/2026 la sottomissione per l'account è bloccata; si usa `aiq`.
