![Docker Pulls](https://img.shields.io/docker/pulls/gaiusaugustus/tiberius)

⚠️ The evidence pipeline has been extended and migrated to [Paludamentum](https://github.com/Gaius-Augustus/Paludamentum)

⚠️ **New Web server available:** [https://bioinf.uni-greifswald.de/tiberius](https://bioinf.uni-greifswald.de/tiberius)

⚠️ Important Update Tiberius 2.0.0 — April 2026
- **Tiberius models for many new clades are now available.**
- **Runtime has been reduced by 30%.**

# Tiberius: End-to-End Deep Learning with an HMM for Gene Prediction

For more information, see the Tiberius clade training [preprint](https://doi.org/10.64898/2026.04.24.720536) or the original Tiberius [paper](https://academic.oup.com/bioinformatics/article/40/12/btae685/7903281).

**Web server.** You can run Tiberius without any local installation at [https://bioinf.uni-greifswald.de/tiberius](https://bioinf.uni-greifswald.de/tiberius). Upload a gzipped genome FASTA, select a clade model and the predicted annotation will be sent vie mail (no account required).

Tiberius is a deep learning-based *ab initio* gene structure prediction tool that end-to-end integrates convolutional
and long short-term memory layers with a differentiable HMM layer. It can be used to predict gene structures from **genomic sequences only** (*ab initio*), while matching the accuracy of tools that use extrinsic evidence.

[Paludamentum](https://github.com/Gaius-Augustus/Paludamentum) runs Tiberius in a Nextflow pipeline that parallelizes it over several GPUs and generates highly precise gene structures from extrinsic evidence, which are then combined with the Tiberius *ab initio* predictions.

> **Core libraries.** Much of Tiberius's core: sequence and annotation data structures, FASTA/GTF I/O, pre- and postprocessing for the models and the differentiable HMM layer is implemented in two separat libraries:
> - [**bricks2marble**](https://github.com/Gaius-Augustus/bricks2marble) — nucleotide/annotation structures, pre- and postprocessing for DL gene-prediction models.
> - **hidten** — the differentiable HMM logic used by the HMM layer.
>
> Tiberius installs both as dependencies (`bricks2marble[tf]`, `hidten[tensorflow]`); this repository contains the model architecture, training, clade-specific models and the launcher. The Nextflow evidence pipeline lives in [Paludamentum](https://github.com/Gaius-Augustus/Paludamentum), which runs Tiberius as one of its gene finders.


![Accuracy comparison for Tiberius *ab initio* predictions](figures/tiberius_acc.png)



## Table of Contents

- [Quick Start](#quick-start)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running Tiberius](#running-tiberius)
  - [Choosing the Model Weights](#choosing-the-model-weights)
  - [Ab Initio Gene Prediction](#ab-initio-gene-prediction)
  - [Multi-GPU runs and extrinsic evidence (Paludamentum)](#multi-gpu-runs-and-extrinsic-evidence-paludamentum)
  - [Running Tiberius with evolutionary information](#running-tiberius-with-evolutionary-information)
  - [Running Tiberius on Different GPUs](#running-tiberius-on-different-gpus)
- [Training Tiberius](#training-tiberius)
- [Tiberius Model](#tiberius-model)
- [Annotations from Tiberius](#annotations-from-tiberius)
- [Troubleshooting](#troubleshooting)
- [How to Cite](#how-to-cite)
- [References](#references)

We are providing pre-trained models for the following clades (see [model_cfg/README.md](model_cfg/README.md) for details):

- **Animals:** Mammalia, Vertebrates, Insecta
- **Plants:** Angiosperms
- **Fungi:** Fungi
- **Algae & Protists:** Diatoms, Chlorophyta


## Quick Start

```shell
# 1. Clone and install the Tiberius launcher
git clone https://github.com/Gaius-Augustus/Tiberius
cd Tiberius
pip install .

# 2. See which pre-trained models are available
python tiberius.py --list_cfg

# 3. Run gene prediction (using Singularity – recommended)
python tiberius.py --singularity --genome genome.fasta \
    --model_cfg mammalia_softmasking_v2 --out tiberius.gtf

# Or without Singularity (requires local dependencies, see Installation below)
python tiberius.py --genome genome.fasta \
    --model_cfg mammalia_softmasking_v2 --out tiberius.gtf
```

Tiberius outputs a **GTF file** or **GFF3 file** with predicted gene structures. You can additionally obtain coding and protein sequences with `--codingseq` and `--protseq`.


## Prerequisites

- **Python >= 3.12**
- **GPU** with at least 8 GB memory recommended (see [recommended batch sizes](#running-tiberius-on-different-gpus)); Tiberius can also run on CPU, but will be significantly slower
- **Singularity** (recommended) — or a local installation of all dependencies (TensorFlow with GPU support, etc.)
- **Nextflow** (only for [Paludamentum](https://github.com/Gaius-Augustus/Paludamentum), the pipeline that parallelizes Tiberius over GPUs and integrates extrinsic evidence)

## Installation

This repository must always be cloned locally, as Tiberius relies on a local launcher script that manages execution and that can pull the Singularity image.
```
git clone https://github.com/Gaius-Augustus/Tiberius
cd Tiberius
pip install .
```

The command above installs the Tiberius Python package itself and is **required in all cases**, including when running Tiberius via Singularity.

Tiberius can be executed either using Singularity, Docker, or with a local installation with all dependencies.

### Option A: Using Singularity (recommended)

No additional installation steps are needed. The `pip install .` above is sufficient. On the first run, pass `--singularity` and Tiberius will automatically download the Singularity image:

```
python tiberius.py --singularity --genome input.fasta \
      --model_cfg mammalia_softmasking_v2 --out tiberius.gtf
```

The image tag used by `--singularity` is pinned in the launcher and cached as `singularity/tiberius_<version>.sif`. On every `--singularity` run Tiberius checks Docker Hub for newer semver tags and prints a warning if one exists; updating is done with `git pull`, the next run auto-pulls the new image. Old cached `.sif` files are kept for rollback; pass `--cleanup_old_singularity_images` to remove them, see [docs/singularity_image.md](docs/singularity_image.md) for more information.

### Option B: Using Docker

If you have root access (or are in the `docker` group), you can use the Docker image directly. The image includes TensorFlow with GPU support and Tiberius. The tools of the [Paludamentum](https://github.com/Gaius-Augustus/Paludamentum) evidence pipeline are in Paludamentum's own image.

```shell
# Pull the image
docker pull gaiusaugustus/tiberius:latest

# Run Tiberius (with GPU access)
docker run --gpus all -v $(pwd):/data gaiusaugustus/tiberius:latest \
    python /opt/Tiberius/tiberius.py --genome /data/genome.fasta \
    --model_cfg mammalia_softmasking_v2 --out /data/tiberius.gtf
```

Note that `--gpus all` requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html). Omit it to run on CPU.

### Option C: Installation from Source

If Singularity is **not** used, Tiberius must be installed together with its dependencies as defined in the `from_source` dependencies in pyproject.toml:
```
pip install .[from_source]
```

**Note:**
If TensorFlow is *not* installed beforehand, `pip install .[from_source]` installs the latest available TensorFlow version.

### Option D: AMD GPUs (ROCm)

A separate ROCm image is published for AMD GPUs:
`gaiusaugustus/tiberius:amd`. The `--singularity` launcher is
NVIDIA-only, so AMD users invoke the container directly.

With Apptainer / Singularity:
```shell
singularity run --rocm docker://gaiusaugustus/tiberius:amd \
    tiberius.py --genome input.fasta \
    --model_cfg insecta --out tiberius.gff3
```

With Docker:
```shell
docker run --device=/dev/kfd --device=/dev/dri \
    -v $(pwd):/data gaiusaugustus/tiberius:amd \
    tiberius.py --genome /data/input.fasta \
    --model_cfg mammalia_softmasking_v2 --out /data/tiberius.gtf
```

The image is built from [docker/Dockerfile.rocm](docker/Dockerfile.rocm)
(defaults: ROCm 6.4 + tensorflow-rocm 2.18.1 on cp312). If your cluster's
host driver requires a different ROCm line, rebuild with
`--build-arg BASE_IMAGE=...`, `--build-arg TF_ROCM_WHEEL=...`,
`--build-arg TF_ROCM_INDEX=...` — see the comments at the top of that file.

### Building Singularity / Docker Images

[docker/build_push.sh](docker/build_push.sh) builds the NVIDIA image from
[docker/Dockerfile](docker/Dockerfile) and
[docker/build_push_rocm.sh](docker/build_push_rocm.sh) the AMD image from
[docker/Dockerfile.rocm](docker/Dockerfile.rocm).

```bash
docker/build_push.sh                 # NVIDIA image
docker/build_push_rocm.sh            # AMD image
TAG=dev docker/build_push.sh         # explicit tag
PUSH=0 docker/build_push.sh          # build only
```


#### Python Libraries

The following Python libraries are required and installed with `pip install .[from_source]`:

- hidten[tensorflow]>=1.0.0
- bricks2marble[tf]>=0.2.0
- numpy
- tensorflow[and-cuda]>=2.17
- biopython
- requests
- packaging>=23.0
- pandas


## Running Tiberius

Tiberius supports several execution modes. The table below gives a quick overview — details for each mode follow in the sections below.

| Mode | What it does | Key arguments |
| ---- | ------------ | ------------- |
| ***Ab initio*** | Gene prediction from genomic sequence only | `--genome`, `--model_cfg` |
| **De novo with ClaMSA** | Uses evolutionary information from ClaMSA as additional input | `--genome`, `--clamsa`, `--model_cfg` |

All modes are invoked through `tiberius.py`. Add `--singularity` to any command to run inside the Singularity container. Parallelization over several GPUs and integration of extrinsic evidence (proteins, RNA-Seq, Iso-Seq) are done by [Paludamentum](https://github.com/Gaius-Augustus/Paludamentum), see [below](#multi-gpu-runs-and-extrinsic-evidence-paludamentum).

### Choosing the Model Weights

Tiberius requires a model config file (`--model_cfg`). The model config is a YAML file that contains the model weights URL and other information about the model. See [model_cfg](model_cfg/README.md) for available configurations and how to create custom ones. You can pass either a full path or a short name (e.g., `diatoms` or `diatoms.yaml`).

> **Note:** Superseded parameter files are archived in [`model_cfg/superseded/`](model_cfg/superseded/) for reproducibility of previously published results. Always use the current parameter files in [`model_cfg/`](model_cfg/) for new analyses.

To list all available model configs and their target species:

```shell
python tiberius.py --list_cfg
```

To inspect the details of a specific model config:

```shell
python tiberius.py --show_cfg --model_cfg diatoms
```

**Softmasking:** Each model config specifies whether it uses the softmasking track as an input feature. For several clades, both variants are available (e.g., `insecta` for softmasked genomes and `insecta_unmasked` for unmasked genomes). An unmasked model can be applied to a softmasked genome without issues — the masking is simply ignored. However, applying a softmasked model to an unmasked genome will degrade prediction accuracy, since the model expects masking information that is not present.

**We generally recommend using unmasked models** as the safer default. Softmasked models can be fragile: if the target genome was masked differently than the training data (e.g., different repeat library or masking tool), accuracy may degrade. Softmasking can provide a small benefit when predicting for species that are distant from the training species, as shown in the original paper for mammalian parameters. See [softmasking_workflow](docs/softmasking_workflow.md) for how to mask repeats and [model_cfg](model_cfg/README.md) for which models require softmasking.

**Using local model:**
Instead of providing a predefined model configuration, you can pass a local model directory via `--model`. The directory must contain:

- `model_config.json` – the model parameters (see `docs/config.json` for an example)
- `model.weights.h5` – the trained model weights

### *Ab Initio* Gene Prediction

To run Tiberius with `tiberius.py`, you need to provide a FASTA file containing the genomic sequences and a model config file (or a local weight file, see above).

Tiberius can be run using **Singularity** for example for a mammalian species with softmasking with the following command:
```shell
# Run Tiberius for a softmasked mammalian genome
python tiberius.py --singularity --genome input.fasta \
    --out output.gtf --model_cfg mammalia_softmasking_v2.yaml
```

In order to run Tiberius with a local installation omit `--singularity`.

Tiberius produces a GTF or GFF3 file containing the predicted gene structures (default: `tiberius.gtf`). The output format is inferred from the file extension, which must be `.gtf`, `.gff`, or `.gff3`. It can also generate FASTA-formatted files of coding sequences and protein sequences when locations are specified using the `--codingseq` and `--protseq` options, respectively.

**Writing multiple output formats simultaneously.** Pass more than one path to `--out` to write several formats in a single run:

```shell
python tiberius.py --genome input.fasta --model_cfg mammalia_softmasking_v2 \
    --out tiberius.gtf tiberius.gff3
```


### Multi-GPU runs and extrinsic evidence (Paludamentum)

[Paludamentum](https://github.com/Gaius-Augustus/Paludamentum) is the Nextflow pipeline around the Gaius-Augustus gene finders. It splits the genome, runs Tiberius on several GPUs in parallel, and, if you give it proteins, RNA-Seq or Iso-Seq, derives a set of high-confidence genes from the evidence and merges it with the Tiberius prediction. Tiberius is a git submodule of Paludamentum; `tiberius.py` itself does not run the pipeline.

```shell
git clone --recursive https://github.com/Gaius-Augustus/Paludamentum
cd Paludamentum && pip install .

# ab initio, parallelized over GPUs on a SLURM cluster
paludamentum --nf_config slurm_generic --genome input.fasta --model_cfg diatoms

# with extrinsic evidence from a params file
paludamentum --params_yaml params.yaml --nf_config slurm_generic
```

The outputs (`tiberius_evidence.gff3`, `tiberius_evidence_proteins.fa`, `tiberius_ab_initio.gff3`), the parameters and the cluster configuration are documented in the Paludamentum repository. Paludamentum runs Tiberius in the Tiberius image and its evidence tools in its own image, so no further installation is needed.

### Running Tiberius with evolutionary information
To run Tiberius in *de novo* mode, evolutionary information data has to be generated with ClaMSA. See [docs/clamsa_data.md](docs/clamsa_data.md) for instructions on how to generate the data. Afterwards, you should have a directory with files named `$clamsa/{prefix}{seq_name}.npz` for each sequence of your FASTA file. You can then run Tiberius with the `--clamsa` argument. Note that your genome has to be softmasked for this mode and that you have to use different training weights than in *ab initio* mode. You can download the model weights from [https://bioinf.uni-greifswald.de/bioinf/tiberius/models/tiberius_denovo_weights_v2.tar.gz](https://bioinf.uni-greifswald.de/bioinf/tiberius/models/tiberius_denovo_weights_v2.tar.gz). Or you can provide Tiberius with the model configuration file `model_cfg/mammalia_clamsa_v2.yaml`
```shell
# Run Tiberius with softmasking
python tiberius.py --genome input.fasta --clamsa $clamsa/{prefix} --out output.gtf --model_cfg mammalia_clamsa_v2.yaml
```

### Running Tiberius on Different GPUs

Tiberius can run on any GPU with at least 8GB of memory. Tiberius will set the batch size automatically, depending on the model and available GPU memory. However in case this fails or runs out of memory, you will need to adjust the batch size to match the memory capacity of your GPU using the `--batch_size` argument. Below is a list of recommended batch sizes for different GPUs, however this may differ in individual cases:
- **A100 (80GB):** batch size of 16
- **RTX 3090 (25GB):** batch size of 8
- **RTX 2070 (8GB):** batch size of 2



## Training Tiberius
We recommend using one of the provided trained models. However, if you want to train Tiberius on your own data, you need at least a genomic sequence file (FASTA) and reference annotations (GTF) for each species. **Note that you can only train on genes with one transcript isoform per gene.** Please remove alternative splicing variants before training. There are two ways to train Tiberius:
1. Training Tiberius with a large dataset that does not fit into memory. See [training_large_data.md](docs/training_large_data.md) for documentation on how to prepare a dataset and train Tiberius with it.
2. Training Tiberius with a small dataset that fits into memory. See [example_train_full.ipynb](test_data/Panthera_pardus/example_train_full.ipynb) for an example on how to load data and train Tiberius on a single genome. This can easily be adapted to train Tiberius on several genomes by first loading the data for all genomes and then training the model. See [training_large_data.md](docs/training_large_data.md) (Step 1) and [softmasking_workflow.md](docs/softmasking_workflow.md) for the preparation of the genome and annotation files.

## Tiberius Model

Tiberius' model consists of CNN, biLSTM, and a differentiable HMM layer.

![Tiberius Architecture](figures/tiberius_architecture.png)


## Annotations from Tiberius

[Tiberius predictions for 1314 mammalian assemblies](https://bioinf.uni-greifswald.de/bioinf/tiberius/genes/tib-tbl.html)

We also provide example annotations for *Homo sapiens* (genome assembly GCF_000001405.40), *Bos taurus* (genome assembly GCF_000003205.7) and *Delphinapterus leucas* (genome assembly GCF_002288925.1) that were generated at the time of writing the paper with Tiberius using the default weights:
```shell
wget https://bioinf.uni-greifswald.de/bioinf/tiberius/anno/Homo_sapiens.gtf.gz
wget https://bioinf.uni-greifswald.de/bioinf/tiberius/anno/Bos_taurus.gtf.gz
wget https://bioinf.uni-greifswald.de/bioinf/tiberius/anno/Delphinapterus_leucas.gtf.gz
```
[Human genome annotation](https://genome.ucsc.edu/s/MaSta/Tiberius_hg38) track on UCSC Genome Browser.


## Troubleshooting

**GPU out of memory:**
Tiberius sets the batch size automatically, if that fails or Tiberius runs out of memory you have to adjust the batch size manually. Reduce `--batch_size`. See [Running Tiberius on Different GPUs](#running-tiberius-on-different-gpus) for recommended values per GPU.

**TensorFlow does not detect the GPU:**
Make sure TensorFlow is installed with GPU support and that compatible CUDA/cuDNN drivers are available. Using the Singularity container (`--singularity`) avoids most driver issues. You can verify GPU visibility with:
```shell
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

**`--seq_len` warning**
In case you set `--seq_len` manually, setting the sequence length to >500,040 can lead to a known TensorFlow error. In this case you have to reduce the `--seq_len` to 500,040 or use the default setting.

**`PackageNotFoundError: No package metadata was found for tiberius`:**
Install the package from the repository root:
```shell
pip install .
# or, for development:
pip install -e .
```

**Unusually low gene count on repeat-rich genomes:**
If Tiberius predicts an unexpectedly low number of genes on a genome with a high fraction of repetitive regions, try hardmasking the genome before running Tiberius. For example, mask repeats with [RED](https://github.com/BioinformaticsToolsmith/Red) and then replace all lowercase bases with `N`s.

## How to Cite

If you use Tiberius, please cite the relevant publication(s).

### Non mammalian Tiberius models

> Lars Gabriel, Tomáš Brůna, Asees Kaur, Anish Krishnan, Felix Ortmann, Asaf Salamov, Samuel Talbot, Felix Becker, Richard Krieg, Christopher W. Wheat, Igor V. Grigoriev, Mario Stanke, Katharina J. Hoff. "Accurate ab initio gene prediction in eukaryotes with Tiberius in multiple clades". *bioRxiv*. 2026. https://doi.org/10.64898/2026.04.24.720536

<details>
<summary>BibTeX</summary>

```bibtex
@article{gabriel2026accurate,
  author    = {Gabriel, Lars and Br{\r{u}}na, Tom{\'a}{\v{s}} and Kaur, Asees and Krishnan, Anish and Ortmann, Felix and Salamov, Asaf and Talbot, Samuel and Becker, Felix and Krieg, Richard and Wheat, Christopher W. and Grigoriev, Igor V. and Stanke, Mario and Hoff, Katharina J.},
  title     = {Accurate ab initio gene prediction in eukaryotes with {Tiberius} in multiple clades},
  journal   = {bioRxiv},
  year      = {2026},
  doi       = {10.64898/2026.04.24.720536},
  publisher = {Cold Spring Harbor Laboratory}
}
```

</details>

### Original Tiberius method

> Lars Gabriel, Felix Becker, Katharina J. Hoff, Mario Stanke. "Tiberius: end-to-end deep learning with an HMM for gene prediction". *Bioinformatics*. Volume 40, Issue 12, December 2024, btae685. https://doi.org/10.1093/bioinformatics/btae685

<details>
<summary>BibTeX</summary>

```bibtex
@article{gabriel2024tiberius,
  author  = {Gabriel, Lars and Becker, Felix and Hoff, Katharina J. and Stanke, Mario},
  title   = {{Tiberius}: end-to-end deep learning with an {HMM} for gene prediction},
  journal = {Bioinformatics},
  volume  = {40},
  number  = {12},
  pages   = {btae685},
  year    = {2024},
  month   = dec,
  doi     = {10.1093/bioinformatics/btae685}
}
```

</details>


## References
  - Gabriel, Lars, et al. "Accurate ab initio gene prediction in eukaryotes with Tiberius in multiple clades." 2026, [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.04.24.720536v1.article-metrics)
  - Gabriel, Lars, et al. "Tiberius: End-to-End Deep Learning with an HMM for Gene Prediction." 2024, [*Bioinformatics*](https://academic.oup.com/bioinformatics/article/40/12/btae685/7903281), [bioRxiv](https://www.biorxiv.org/content/early/2024/07/23/2024.07.21.604459)
  - [Popular science podcast on this paper generated with NotebookLM](https://bioinf.uni-greifswald.de/bioinf/tiberius/pod/Tiberius.wav)
  - Processed RefSeq annotations used for training, validation and evaluation as described in the paper.
`wget https://bioinf.uni-greifswald.de/bioinf/tiberius/anno/ref_annot.tar.gz`
