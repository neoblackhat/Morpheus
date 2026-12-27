Morpheus: CPU-Cache Native Evolutionary AI

![concept](images/concept.png)

# Morpheus

**Morpheus** is an experimental, cache-resident cognitive architecture built on biological evolution, Sparse Distributed Representations (SDR), and strict hardware frugality. Instead of relying on dense floating-point matrix multiplications on GPUs, it executes integer and bitwise operations designed to live inside CPU cache memory (`L1` / `L2` / `L3`).

---

## 1. Core Philosophy

* **Anti-Wastefulness & Cache Locality:** The primary bottleneck in modern AI is moving data between RAM and compute units (the von Neumann bottleneck). Keeping active instincts (`L1`), associative contexts (`L2`), and myelinated reflexes inside CPU caches brings computation close to Near-Memory Computing.
* **Dual-Process Cognition (System 1 & System 2):**
  * **System 1 (`L1` + `L2` + `Myelin`):** Sub-microsecond reflexive responses, Winner-Takes-All associative recall, and automated action chains.
  * **System 2 (`RAM` Hippocampus + `Surprise`):** Triggered only when predictive accuracy drops or novelty is detected; searches episodic memory and inhibits previously painful actions.
* **Offline Sleep & Anti-Forgetting (`core_sleep`):** During idle cycles, the engine merges redundant hippocampal episodes, consolidates invariants into `L1`/`L2`, applies synaptic locking (`l1_lock`) to prevent catastrophic forgetting of previously learned domains, and clears temporary RAM to maintain a fixed ~1.5 MB memory footprint.
* **Phylogeny vs. Ontogeny (`.dna` & `.mrph`):** Supports multi-core evolutionary search via OpenMP (`population_evolve`) and exports compressed innate instincts into portable `.dna` genomes to spawn pre-adapted organisms on any target CPU.

---

## 2. Native C Architecture (`engine.c`)

The cognitive engine is implemented in pure C (`engine.c`) with zero external dependencies and exposed to Python via `ctypes` (`morpheus_bridge.py`):

* **1024-Bit Sparse Distributed Encoding (`core_encode_raw`):** Tokenized Locality-Sensitive Hashing (LSH) projects raw text, system logs, code, or sensor dictionaries into 1024-bit (`16 × uint64_t`) sparse vectors processed via hardware `POPCNT` and `CTZ` instructions.
* **Self-Supervised Predictive World Model (`pred_weights`):** A `1024 × 1024` integer transition matrix learns temporal causality without labels, driving intrinsic curiosity, surprise interrupts, and zero-shot anomaly detection.
* **Dynamic Myelination (`MyelinChain`):** Compresses recurring multi-step sequences (e.g., motor habits or linguistic syllables) into single-trigger shortcuts, with cooperative 1-tick interruption for urgent reflexes and boredom-driven demyelination to avoid loops.
* **Mirror-Neuron Imitation (`core_imitate`):** Enables rapid supervised or observational learning (e.g., reading texts or code at ~20,000 chars/sec on a single CPU core) alongside reinforcement-driven exploration.

---

## 3. Repository Structure

* **`engine.c`** — Native C cognitive core (SDR encoder, `L1`/`L2`/`Myelin`/`RAM`, predictive model, offline sleep, OpenMP population evolution, `.mrph`/`.dna` serialization).
* **`morpheus_bridge.py`** — Zero-overhead Python `ctypes` wrapper (`NativeBioAgent` and `NativePopulation`).
* **`agent.py` / `evolve.py` / `env_composition.py`** — Drop-in integration with the 2D compositional grid world and physical invariant verification (`InvariantDeriver`).
* **`1_evolve_species.py` & `2_run_organism.py`** — Two-stage evolutionary pipeline demonstrating cross-CPU knowledge transfer via `species.dna` (Baldwin effect).
* **`read_with_sleep.py`** — Sequential multi-domain text learning with offline memory consolidation (`brain.sleep()`) and anti-forgetting validation.
* **`linux_sentinel.py`** — Real-time, unsupervised Linux system log (`journalctl -f`) anomaly detector powered by predictive surprise.
* **`api_server.py`** — FastAPI service for streaming code and text batches (`/ingest`, `/generate`, `/save`).
* **`inspect_mrph.py`** — Binary inspector for `.mrph` brain snapshots.

---

## 4. Quick Start

### Compile the Native C Core

**Linux / macOS:**
```bash
gcc -O3 -march=native -fopenmp -shared -fPIC engine.c -o libmorpheus.so
```

**Windows (MinGW):**
```bash
gcc -O3 -march=native -fopenmp -shared engine.c -o morpheus.dll
```

### Run Experiments

```bash
# 1. Evolve a species on multi-core CPU and export portable DNA
python 1_evolve_species.py

# 2. Spawn a new organism from DNA and adapt in real time
python 2_run_organism.py

# 3. Sequential reading with offline sleep & anti-forgetting test
python read_with_sleep.py

# 4. Real-time Linux journalctl anomaly sentinel
python linux_sentinel.py

# 5. Start the FastAPI knowledge ingestion & generation server
uvicorn api_server:app --reload
```

---

## 5. Benchmarks & Empirical Observations

* **Throughput:** ~18,000–20,000 characters/sec during observational reading (`core_imitate`) and >50,000 ticks/sec in autonomous streaming mode on a single CPU core.
* **Memory Footprint:** Strictly bounded (~1.5 MB total core state including 1024-bit `L1` weights, `1024×1024` predictive matrix, `2048`-slot `L2` cache, and `4096`-slot circular `RAM` hippocampus).
* **Zero-Shot Anomaly Detection:** Adapts to normal `systemd` / `journalctl` background noise within ~80–100 log lines (>80% predictive accuracy) and flags novel kernel/system faults without hardcoded regex rules.

---

## Sources & Inspiration

* [AutoML-Zero: Evolving Machine Learning Algorithms From Scratch](https://arxiv.org/abs/2003.03384) ([GitHub](https://github.com/google-research/google-research/tree/master/automl_zero))
* [Tierra Artificial Life Simulation](https://tomray.me/tierra/) ([Wikipedia](https://en.wikipedia.org/wiki/Tierra_(computer_simulation)))
* [Avida Digital Evolution Platform](https://avida-ed.msu.edu/app/AvidaED.html) ([Dr. Charles Ofria](https://ofria.com/))
* [Gödel Machines: Self-Referential Universal Problem Solvers](https://arxiv.org/abs/cs/0309048)
* [The Baldwin Effect](https://en.wikipedia.org/wiki/Baldwin_effect)

---

## License

Licensed under the GNU General Public License v3.0 (`GPL-3.0`).

