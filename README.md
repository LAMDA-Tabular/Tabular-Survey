# Representation Learning for Tabular Data: A Comprehensive Survey

Awesome Tabular Deep Learning for "[Representation Learning for Tabular Data: A Comprehensive Survey](https://arxiv.org/abs/2504.16109)". If you use any content of this repo for your work, please cite the following bib entry: 

```
@article{jiang2026tabularsurvey,
         journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
         title={Representation Learning for Tabular Data: A Comprehensive Survey},
         author={Jun-Peng Jiang and
                 Si-Yang Liu and
                 Hao-Run Cai and
                 Qi-Le Zhou and
                 Han-Jia Ye},
         year={2026},
         volume={48},
         number={6},
         pages={6488-6508}
}


@article{jiang2025tabularsurvey,
         title={Representation Learning for Tabular Data: A Comprehensive Survey}, 
         author={Jun-Peng Jiang and
                 Si-Yang Liu and
                 Hao-Run Cai and
                 Qile Zhou and
                 Han-Jia Ye},
         journal={arXiv preprint arXiv:2504.16109},
         year={2025}
}
```

Feel free to [create new issues](https://github.com/LAMDA-Tabular/Tabular-Survey/issues/new) or [drop me an email](mailto:jiangjp@lamda.nju.edu.cn) if you find any interesting paper missing in our survey, and we shall include them in the next version.

## Updates

[01/2026] Accepted to [TPAMI](https://ieeexplore.ieee.org/document/11369258).

[04/2025] [arXiv](https://arxiv.org/abs/2504.16109) paper has been released.

[04/2025] The repository has been released.

## Introduction

Tabular data, structured as rows and columns, is among the most prevalent data types in machine learning classification and regression applications. Models for learning from tabular data have continuously evolved, with Deep Neural Networks (DNNs) recently demonstrating promising results through their capability of representation learning. 
In this survey, we systematically introduce the field of tabular representation learning, covering the background, challenges, and benchmarks, along with the pros and cons of using DNNs.
We organize existing methods into three main categories according to their generalization capabilities: **specialized, transferable, and general models**. **Specialized models** focus on tasks where training and evaluation occur within the same data distribution. We introduce a hierarchical taxonomy for specialized models based on the key aspects of tabular data—features, samples, and objectives—and delve into detailed strategies for obtaining high-quality feature- and sample-level representations.
**Transferable models** are pre-trained on one or more datasets and subsequently fine-tuned on downstream tasks, leveraging knowledge acquired from homogeneous or heterogeneous sources, or even cross-modalities such as vision and language. 
**General models**, also known as tabular foundation models, extend this concept further, allowing direct application to downstream tasks without additional fine-tuning. We group these general models based on the strategies used to adapt across heterogeneous datasets.
Additionally, we explore ensemble methods, which integrate the strengths of multiple tabular models. Finally, we discuss representative extensions of tabular learning, including open-environment tabular machine learning, multimodal learning with tabular data, and tabular understanding tasks.

<div align="center">
  <img src="resources/taxo.png" width="90%">
</div>
<div align="center">
  <img src="resources/Tabular_Deep_Learning.svg" width="100%" alt="Tabular deep learning taxonomy comparing specialized, transferable and general methods, with ensembles and other extensions">
</div>

## Some Basic Resources
### Benchmarks

Linked benchmark names open their leaderboards.

| Date | Name                                  | Paper or release                                             | Publication | Code or data                                                 |
| ---- | ------------------------------------- | ------------------------------------------------------------ | ----------- | ------------------------------------------------------------ |
| 2026 | Order or Not | [Order or Not: TabPFN in Mixed-Variable Bayesian Optimization for Engineering Design](https://arxiv.org/abs/2612.37870) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/chrishat310/order-or-not) |
| 2026 | TaR-ViR | [Beyond Text-Only: Towards Multimodal Table Retrieval in Open-World](https://openreview.net/forum?id=4QPgqdQmYn) | ICLR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Trustworthy-Information-Access/Tab-ViR) |
| 2026 | TABLET | [TABLET: A Large-Scale Dataset for Robust Visual Table Understanding](https://openreview.net/forum?id=5UbeQDlYDj) | ICLR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/alonsoapp/TABLET) |
| 2026 | SPARTA | [SPARTA: Scalable and Principled Benchmark of Tree-Structured Multi-hop QA over Text and Tables](https://openreview.net/forum?id=8KE9qvKhM4) | ICLR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/pshlego/SPARTA/tree/main) |
| 2026 | TabStruct | [TabStruct: Measuring Structural Fidelity of Tabular Data](https://openreview.net/forum?id=XOPH34Extq) | ICLR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/SilenceX12138/TabStruct) |
| 2026 | TopBench | [TopBench: A Benchmark for Implicit Prediction and Reasoning over Tabular Question Answering](https://arxiv.org/abs/2604.28076) | ICML | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LAMDA-Tabular/TopBench) |
| 2026 | TEmBed | [Towards Universal Tabular Embeddings: A Benchmark Across Data Tasks](https://arxiv.org/abs/2604.21696) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/IBM/table-representation-evals) |
| 2026 | Tabular DL Optimizer Benchmark | [Benchmarking Optimizers for MLPs in Tabular Deep Learning](https://arxiv.org/abs/2604.15297) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/tabular-dl-optimizers) |
| 2026 | [BeyondArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=beyondarena) | [Beyond IID: How General Are Tabular Foundation Models, Really?](https://arxiv.org/abs/2606.30410) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/autogluon/tabarena) |
| 2026 | [TabBioMed](https://huggingface.co/spaces/TabBioMed/leaderboard) | [TabBioMed: A Large-Scale Benchmark for Biomedical Tabular Learning](https://arxiv.org/abs/2611.23779) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/AI-sandbox/TabBioMed) |
| 2026 | Tabular Attention Benchmark | [Benchmarking Attention for Tabular Foundation Models](https://arxiv.org/abs/2609.31306) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/SAP-samples/tabular-attention-benchmark) |
| 2026 | [STRABLE](https://gblayer.github.io/strable-leaderboard/) | [STRABLE: Benchmarking Tabular Machine Learning with Strings](https://arxiv.org/abs/2605.12292) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/soda-inria/strable) |
| 2026 | [MulTaBench](https://huggingface.co/spaces/multabench/leaderboard) | [MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image](https://arxiv.org/abs/2605.10616) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/alanarazi7/MulTaBench) |
| 2026 | [RamanBench](https://huggingface.co/spaces/HTW-KI-Werkstatt/RamanBench) | [RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy](https://arxiv.org/abs/2605.02003) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/ml-lab-htw/RamanBench) |
| 2026 | Multivariate ScoringBench | [Multivariate ScoringBench: Benchmarking Multivariate Joint Distributional Regression](https://arxiv.org/abs/2612.28489) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/jonaslandsgesell/ScoringBench#multivariate-benchmark-d-dimensional-targets) |
| 2026 | Tabular-Gauge | [Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners](https://arxiv.org/abs/2612.25964) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Siri1702/Tabular-Gauge-Benchmark) |
| 2026 | OTBench | [One Table, Many Queries: Benchmarking Generalist Tabular Models Across Generation, Imputation, and Prediction](https://arxiv.org/abs/2611.13001) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/limix-ldm-ai/OTBench) |
| 2026 | TabReliBench | [TabReliBench: Evaluating Tabular Foundation Models Beyond Predictive Accuracy](https://arxiv.org/abs/2610.13654) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Tianqi-Zhao/TabReliBench) |
| 2026 | [SelectArena](https://huggingface.co/spaces/SelectArena/Leaderboard) | [SelectArena: A Modern Benchmark for Feature Selection on Real-world Tabular Data](https://arxiv.org/abs/2610.13644) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/schaeferbasti/SelectArena) |
| 2026 | [CausalArena](https://huggingface.co/spaces/LAMDA-Tabular/CausalArena-leaderboard) | [CausalArena: Benchmarking Causal Discovery in the Foundation Model Era](https://arxiv.org/abs/2609.11897) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Rigel-Alpha/CausalArena_code) |
| 2026 | [TabBench-Bio](https://tabbench-bio.eu/) | [TabBench-Bio: A Living Benchmark for Machine Learning on High-Dimensional Biomedical Tables](https://arxiv.org/abs/2609.07441) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/not-a-feature/TabBench-Bio) |
| 2026 | [RelArena-α](https://huggingface.co/spaces/RelArena/leaderboard) (Relational) | [Advancing Open and Reproducible Relational Learning: RelArena-α, TabPFN-Rel and RPI](https://arxiv.org/abs/2608.16319) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/relarena) |
| 2026 | GHGbench | [GHGbench: A Unified Multi-Entity, Multi-Task Benchmark for Carbon Emission Prediction](https://arxiv.org/abs/2605.13743) | CoRR |  |
| 2026 | V4FinBench | [V4FinBench: Benchmarking Tabular Foundation Models, LLMs, and Standard Methods on Corporate Bankruptcy Prediction](https://arxiv.org/abs/2605.10896) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/genwro-ai/V4FinBench) |
| 2026 | [ScoringBench](https://scoringbench.com/) | [ScoringBench: A Benchmark for Evaluating Tabular Foundation Models with Proper Scoring Rules](https://arxiv.org/abs/2603.29928) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/jonaslandsgesell/ScoringBench) |
| 2026 | Conditional density estimation | [Benchmarking Tabular Foundation Models for Conditional Density Estimation in Regression](https://arxiv.org/abs/2603.26611) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/rizbicki/tabDensityComparisons) |
| 2026 | TabularMath | [TabularMath: Evaluating Computational Extrapolation in Tabular Learning via Program-Verified Synthesis](https://arxiv.org/abs/2602.02523) | CoRR | [Data](https://huggingface.co/datasets/Anonymous-NeurIPS26-TabularMath/TabularMath) |
| 2026 | SALT-KG | [SALT-KG: A Benchmark for Semantics-Aware Learning on Enterprise Tables](https://arxiv.org/abs/2601.07638) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/SAP-archive/salt-kg) |
| 2026 | TabBench V2 | [TabBench V2: The new version of the open evaluation suite for tabular classification](https://www.neuralk.ai/post/tabbench-v2-the-new-version-of-the-open-evaluation-suite-for-tabular-classification) | Neuralk | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Neuralk-AI/TabBench) |
| 2025 | [TabArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=tabarena) | [TabArena: A Living Benchmark for Machine Learning on Tabular Data](https://arxiv.org/abs/2506.16791) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/autogluon/tabarena) |
| 2025 | TextTabBench | [Towards Benchmarking Foundation Models for Tabular Data With Text](https://arxiv.org/abs/2507.07829) | ICML WS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/mrazmartin/TowardsTextTabBench) [Data](https://github.com/mrazmartin/TextTabBench) |
| 2025 | MLE-Bench                             | [MLE-Bench: Evaluating Machine Learning Agents on Machine Learning Engineering](https://arxiv.org/abs/2410.07095) | ICLR        | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/openai/mle-bench) |
| 2025 | TabReD                                | [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks](https://arxiv.org/abs/2406.19380) | ICLR        | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/tabred) |
| 2024 | Data-Centric Benchmark                | [A Data-Centric Perspective on Evaluating Machine Learning Models for Tabular Data](https://arxiv.org/abs/2407.02112) | NeurIPS     | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/atschalz/dc_tabeval) |
| 2024 | Better-by-Default                     | [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://arxiv.org/abs/2407.04491) | NeurIPS     | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/dholzmueller/pytabkit) |
| 2024 | [TALENT](https://huggingface.co/spaces/LAMDA-Tabular/TALENT-leaderboard) (LAMDA-Tabular-Bench) | [A Closer Look at Deep Learning Methods on Tabular Datasets](https://arxiv.org/abs/2407.00956) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LAMDA-Tabular/TALENT) |
| 2024 | DMLR-ICLR24-Datasets-for-Benchmarking | [Towards Quantifying the Effect of Datasets for Benchmarking: A Look at Tabular Machine Learning](https://ml.informatik.uni-freiburg.de/wp-content/uploads/2024/04/61_towards_quantifying_the_effect.pdf) | DMLR        | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/automl/dmlr-iclr24-datasets-for-benchmarking) |
| 2023 | TableShift                            | [Benchmarking Distribution Shift in Tabular Data with TableShift](https://arxiv.org/abs/2312.07577) | NeurIPS     | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/mlfoundations/tableshift) |
| 2023 | TabZilla                              | [When Do Neural Nets Outperform Boosted Trees on Tabular Data?](https://arxiv.org/abs/2305.02997) | NeurIPS     | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/naszilla/tabzilla) |
|   2023  |EncoderBenchmarking |[A benchmark of categorical encoders for binary classification](https://arxiv.org/abs/2307.09191)|NeurIPS| [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/DrCohomology/EncoderBenchmarking)|
| 2022 | Grinsztajn et al. Benchmark           | [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815) | NeurIPS     | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LeoGrin/tabular-benchmark) |
| 2021 | RTDL                                  | [Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959) | NeurIPS     | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/rtdl-revisiting-models) |
| 2021 | WellTunedSimpleNets                   | [Well-tuned Simple Nets Excel on Tabular Datasets](https://arxiv.org/abs/2106.11189) | NeurIPS     | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/machinelearningnuremberg/WellTunedSimpleNets) |

### Awesome Deep Tabular Toolboxs

- [**RTDL**](https://github.com/yandex-research/rtdl): A collection of papers and packages on deep learning for tabular data.
- [**TALENT**](https://github.com/LAMDA-Tabular/TALENT) provides a common interface for benchmarking tabular foundation models, deep networks, and classical methods on 300 datasets.
- [**TabKit**](https://github.com/LAMDA-Tabular/TabKit): A PyTorch framework for tabular foundation models with modular architectures and a shared scikit-learn-style interface for classification and regression.
- [**pytorch_tabular**](https://github.com/manujosephv/pytorch_tabular): A standard framework for modelling Deep Learning Models for tabular data.
- [**pytorch-frame**](https://github.com/pyg-team/pytorch-frame): A modular deep learning framework for building neural network models on heterogeneous tabular data.
- [**DeepTables**](https://github.com/DataCanvasIO/DeepTables): An easy-to-use toolkit that enables deep learning to unleash great power on tabular data.
- [**AutoGluon**](https://github.com/autogluon/autogluon): A toolbox which automates machine learning tasks and enables to easily achieve strong predictive performance.
- ...

### Other Awesome Repositories
> **TabPFN and related repositories**

See [General Methods](#general-methods) for recent papers and technical reports, or browse [additional model releases](#additional-model-releases).

- [**TabPFN v1**](https://github.com/PriorLabs/TabPFN/tree/tabpfn_v1): [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848).
- [**TabPFN v2**](https://github.com/PriorLabs/TabPFN): [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6).
- [**TabPFN extensions**](https://github.com/PriorLabs/tabpfn-extensions).
- [**TabPFN-Time-Series**](https://github.com/PriorLabs/tabpfn-time-series): [The Tabular Foundation Model TabPFN Outperforms Specialized Time Series Forecasting Models Based on Simple Features](https://arxiv.org/abs/2501.02945).
- [**TabICL**](https://github.com/soda-inria/tabicl): [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://arxiv.org/abs/2502.05564).
- [**TICL**](https://github.com/microsoft/ticl):
  - [MotherNet: A Foundational Hypernetwork for Tabular Classification](https://arxiv.org/abs/2312.08598); 
  - [TabFlex: Scaling Tabular Learning to Millions with Linear Attention](https://openreview.net/forum?id=f8aganC0tN); 
  - [GAMFormer](https://arxiv.org/abs/2410.04560).
- ...

> **Some summary repositories**

- [Awesome-Tabular-LLMs](https://github.com/SpursGoZmy/Awesome-Tabular-LLMs)

- [Awesome-LLM-Tabular](https://github.com/johnnyhwu/Awesome-LLM-Tabular)

- [Tabular-LLM](https://github.com/SpursGoZmy/Tabular-LLM)

- [LLM-on-Tabular-Data-Prediction-Table-Understanding-Data-Generation](https://github.com/tanfiona/LLM-on-Tabular-Data-Prediction-Table-Understanding-Data-Generation)

- [Resources for Data Centric AI](https://github.com/HazyResearch/data-centric-ai)

- [TabSurvey](https://github.com/kathrinse/TabSurvey)



## Specialized Methods

| Date |      Name      |                            Paper                             |     Publication     |                             Code                             |
| -- | ------------ | ---------------------------------------------------------- | ----------------- | ---------------------------------------------------------- |
| 2026 | CLOUDSPLAT | [CLOUDSPLAT: Distributional Contrastive Learning for Tabular Data](https://arxiv.org/abs/2612.44379) | ICML Workshop | |
| 2026 | MetaFit | [Large language models as knowledge-guided optimizers for interpretable small-sample tabular learning](https://arxiv.org/abs/2612.42039) | CoRR | |
| 2026 | KERMIT-Boost | [Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting](https://arxiv.org/abs/2612.40352) | CoRR | |
| 2026 | pTNAS | [pTNAS: Progressive Neural Architecture Search for Tabular Data](https://icml.cc/virtual/2026/poster/66496) | ICML | |
| 2026 | TabPack | [TabPack: Efficient Hyperparameter Ensembles for Tabular Deep Learning](https://arxiv.org/abs/2607.05380) | ICML | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/tabpack) |
| 2025 |   xRFM    | [xRFM: Accurate, scalable, and interpretable feature learning models for tabular data](https://arxiv.org/abs/2508.10053) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/dmbeaglehole/xRFM) |
| 2025 |   RFM    | [Mechanism for feature learning in neural networks and backpropagation-free machine learning models](https://www.science.org/doi/10.1126/science.adi5639) |        Science         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/aradha/recursive_feature_machines/tree/pip_install) |
| 2025 |   TabAutoPNPNet    | [Leveraging Periodicity for Tabular Deep Learning](https://www.mdpi.com/2079-9292/14/6/1165) |        Electronics         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/matteo-rizzo/periodic-tabular-dl) |
| 2025 |   ModernNCA    | [Revisiting Nearest Neighbor for Tabular Data: A Deep Tabular Baseline Two Decades Later](https://openreview.net/forum?id=JytL2MrlLT) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/qile2000/LAMDA-TALENT) |
| 2025 |   TabM    | [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/tabm) |
| 2024 |  ExcelFormer   | [Can a deep learning model be a sure bet for tabular prediction?](https://dl.acm.org/doi/abs/10.1145/3637528.3671893) |         KDD         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/whatashot/excelformer) |
| 2024 |    AMFormer    | [Arithmetic feature interaction is necessary for deep tabular learning](https://ojs.aaai.org/index.php/AAAI/article/view/29033) |        AAAI         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/aigc-apps/AMFormer) |
| 2024 |     GRANDE     | [GRANDE: gradient-based decision tree ensembles for tabular data](https://openreview.net/forum?id=XEFWBxi075) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/s-marton/GRANDE) |
| 2024 |    DOFEN     | [DOFEN: Deep Oblivious Forest ENsemble](https://arxiv.org/abs/2412.16534) |       NeurIPS       | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Sinopac-Digital-Technology-Division/DOFEN) |
| 2024 |    RealMLP     | [Better by default: Strong pre-tuned mlps and boosted trees on tabular data](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2ee1c87245956e3eaa71aaba5f5753eb-Abstract-Conference.html) |       NeurIPS       | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/dholzmueller/pytabkit) |
| 2024 |     BiSHop     | [Bishop: Bi-directional cellular learning for tabular data with generalized sparse modern hopfield model](https://proceedings.mlr.press/v235/xu24l.html) |        ICML         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/MAGICS-LAB/BiSHop) |
| 2024 |   SwitchTab    | [Switchtab: Switched autoencoders are effective tabular learners](https://ojs.aaai.org/index.php/AAAI/article/view/29523) |        AAAI         |                                                              |
| 2024 |     PTaRL      | [Ptarl: Prototype-based tabular representation learning via space calibration](https://openreview.net/forum?id=G32oY4Vnm8) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/HangtingYe/PTaRL) |
| 2024 |      TabR      | [Tabr: Tabular deep learning meets nearest neighbors in 2023](https://openreview.net/forum?id=rhgIgTSSxW) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/tabular-dl-tabr) |
| 2023 |                | [An inductive bias for tabular deep learning](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8671b6dffc08b4fcf5b8ce26799b2bef-Abstract-Conference.html) |       NeurIPS       |                                                              |
| 2023 |     TabRet     | [Tabret: Pre-training transformer-based tabular models for unseen columns](https://arxiv.org/abs/2303.15747) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/pfnet-research/tabret) |
| 2023 |     Trompt     | [Trompt: Towards a better deep neural network for tabular data](https://proceedings.mlr.press/v202/chen23c.html) |        ICML         |                                                              |
| 2023 |     TANGOS     | [Tangos: Regularizing tabular neural networks through gradient orthogonalization and specialization](https://openreview.net/forum?id=n6H86gW8u0d) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/alanjeffares/TANGOS) |
| 2022 |    MLP-PLR     | [On embeddings for numerical features in tabular deep learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html) |       NeurIPS       | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Yura52/tabular-dl-num-embeddings) |
| 2022 |     SAINT      | [SAINT: Improved neural networks for tabular data via row attention and contrastive pre-training](https://openreview.net/forum?id=FiyUTAy4sB8) |     NeurIPS WS      | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/somepago/saint) |
| 2022 |     DANets     | [Danets: Deep abstract networks for tabular data classification and regression](https://ojs.aaai.org/index.php/AAAI/article/view/20309) |        AAAI         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/WhatAShot/DANet) |
| 2022 |      DNNR      | [DNNR: differential nearest neighbors regression](https://proceedings.mlr.press/v162/nader22a.html) |        ICML         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/younader/DNNR) |
| 2022 |    Hopular     | [Hopular: Modern hopfield networks for tabular data](https://arxiv.org/abs/2206.00664) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/ml-jku/hopular) |
| 2022 |    LSPIN     | [Locally Sparse Neural Networks for Tabular Biomedical Data](https://proceedings.mlr.press/v162/yang22i.html) |        ICML         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/jcyang34/lspin) |
| 2021 | Net-DNF | [Net-DNF: Effective Deep Modeling of Tabular Data](https://openreview.net/pdf?id=73WTGs96kho) |       ICLR      |  |
| 2021 | FT-Transformer | [Revisiting deep learning models for tabular data](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html) |       NeurIPS       | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/rtdl) |
| 2021 |     TabNet     | [Tabnet: Attentive interpretable tabular learning](https://ojs.aaai.org/index.php/AAAI/article/view/16826) |        AAAI         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/dreamquark-ai/tabnet) |
| 2021 |     DCNv2      | [DCN V2: improved deep & cross network and practical lessons for web-scale learning to rank systems](https://dl.acm.org/doi/abs/10.1145/3442381.3450078) |         WWW         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/CharlesShang/DCNv2) |
| 2021 |                | [Well-tuned simple nets excel on tabular datasets](https://proceedings.neurips.cc/paper/2021/hash/c902b497eb972281fb5b4e206db38ee6-Abstract.html) |       NeurIPS       | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/machinelearningnuremberg/WellTunedSimpleNets) |
| 2021 |      NPT       | [Self-attention between datapoints: Going beyond individual input-output pairs in deep learning](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f1507aba9fc82ffa7cc7373c58f8a613-Abstract.html) |       NeurIPS       | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/OATML/Non-Parametric-Transformers) |
| 2020 |                | [Survey on categorical data for neural networks](https://link.springer.com/article/10.1186/s40537-020-00305-w#auth-Taghi_M_-Khoshgoftaar-Aff1) | Journal of big data |                                                              |
| 2020 | TabTransformer | [Tabtransformer: Tabular data modeling using contextual embeddings](https://arxiv.org/abs/2012.06678) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/lucidrains/tab-transformer-pytorch) |
| 2020 |    GrowNet     | [Gradient boosting neural networks: Grownet](https://arxiv.org/abs/2002.07971) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/sbadirli/GrowNet) |
| 2020 |      NODE      | [Neural oblivious decision ensembles for deep learning on tabular data](https://openreview.net/forum?id=r1eiu2VtwH) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Qwicen/node) |
| 2020 |      STG       | [Feature Selection using Stochastic Gates](https://proceedings.mlr.press/v119/yamada20a.html) |        ICML         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/runopti/stg) |
| 2019 |    AutoInt     | [Autoint: Automatic feature interaction learning via self-attentive neural networks](https://dl.acm.org/doi/abs/10.1145/3357384.3357925) |        CIKM         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/DeepGraphLearning/RecommenderSystems) |
| 2018 |      RLNs      | [Regularization learning networks: deep learning for tabular datasets](https://proceedings.neurips.cc/paper_files/paper/2018/hash/500e75a036dc2d7d2fec5da1b71d36cc-Abstract.html) |       NeurIPS       | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/irashavitt/regularization_learning_networks) |
| 2017 |      SNN       | [Selfnormalizing neural networks](https://proceedings.neurips.cc/paper_files/paper/2017/hash/5d44ee6f2c3f71b73125876103c8f6c4-Abstract.html) |        NIPS         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/bioinf-jku/SNNs) |



## Transferable Methods

| Date | Name             | Paper                                                        | Publication        | Code                                                         |
| ---: | :--------------- | :----------------------------------------------------------- | :----------------- | :----------------------------------------------------------- |
| 2026 | CoCoTab | [CoCoTab: Learning Column Correlations to Fine-Tune Tabular Foundation Models for Insurance Classification](https://arxiv.org/abs/2612.34981) | CoRR | |
| 2026 |  | [When Does Fine-Tuning Help Tabular Foundation Models?](https://arxiv.org/abs/2612.31665) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/hujuDev/tfm-finetuning) |
| 2026 | TANI | [TANI: Tabular Foundation Model Adaptation for Causal Inference under Network Interference](https://arxiv.org/abs/2612.18119) | CoRR | |
| 2026 | TabularBERT | [TabularBERT: Binning-Based Self-Supervised Learning for Tabular Representation](https://icml.cc/virtual/2026/poster/63601) | ICML | |
| 2026 | TL-ANDI | [Context-Constrained Transfer Learning for Tabular Foundation Models via Data Distillation](https://arxiv.org/abs/2607.04809) | CoRR | |
| 2026 |  | [Schema-Adaptive Tabular Representation Learning with LLMs for Generalizable Multimodal Clinical Reasoning](https://arxiv.org/abs/2604.11835) | CoRR | |
| 2025 |                  | [A survey on self-supervised learning for non-sequential tabular data](https://link.springer.com/article/10.1007/s10994-024-06674-0) | Machine Learning   | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/wwweiwei/awesome-self-supervised-learning-for-tabular-data) |
| 2025 | Tab2Visual       | [Tab2Visual: Overcoming Limited Data in Tabular Data Classification Using Deep Learning with Visual Representations](https://arxiv.org/abs/2502.07181) | CoRR               |                                                              |
| 2024 | LFR              | [Self-supervised representation learning from random data projectors](https://openreview.net/forum?id=EpYnZpDpsQ) | ICLR               |                                                              |
| 2024 | UniTabE          | [UniTabE: A Universal Pretraining Protocol for Tabular Foundation Model in Data Science](https://openreview.net/forum?id=6LLho5X6xV) | ICLR               |                                                              |
| 2024 | CM2              | [Towards cross-table masked pretraining for web data mining](https://dl.acm.org/doi/abs/10.1145/3589334.3645707) | WWW                | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Chao-Ye/CM2) |
| 2024 | TP-BERTa         | [Making pre-trained language models great on tabular prediction](https://openreview.net/forum?id=anzIzGZuLi) | ICLR               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/jyansir/tp-berta) |
| 2024 | CARTE            | [CARTE: pretraining and transfer for tabular learning](https://proceedings.mlr.press/v235/kim24d.html) | ICML               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/soda-inria/carte) |
| 2024 | FeatLLM          | [Large language models can automatically engineer features for few-shot tabular learning](https://proceedings.mlr.press/v235/han24f.html) | ICML               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Sungwon-Han/FeatLLM) |
| 2024 | LM-IGTD          | [LM-IGTD: a 2d image generator for low-dimensional and mixed-type tabular data to leverage the potential of convolutional neural networks](https://arxiv.org/abs/2406.14566) | CoRR               |                                                              |
| 2023 | DoRA             | [Dora: Domain-based self-supervised learning framework for low-resource real estate appraisal](https://dl.acm.org/doi/abs/10.1145/3583780.3615470) | CIKM               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/wwweiwei/DoRA) |
| 2023 |                  | [Transfer learning with deep tabular models](https://openreview.net/forum?id=b0RuGUYo8pA) | ICLR               |                                                              |
| 2023 | ReConTab         | [Recontab: Regularized contrastive representation learning for tabular data](https://arxiv.org/abs/2310.18541) | CoRR               |                                                              |
| 2023 | TabRet           | [Tabret: Pre-training transformer-based tabular models for unseen columns](https://arxiv.org/abs/2303.15747) | CoRR               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/pfnet-research/tabret) |
| 2023 | ORCA             | [Cross-modal fine-tuning: Align then refine](https://proceedings.mlr.press/v202/shen23e.html) | ICML               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/sjunhongshen/ORCA) |
| 2023 | TabToken         | [Unlocking the transferability of tokens in deep models for tabular data](https://arxiv.org/abs/2310.15149) | CoRR               |                                                              |
| 2023 |                  | [Transfer learning with deep tabular models](https://openreview.net/forum?id=b0RuGUYo8pA) | ICLR               |                                                              |
| 2023 | Xtab             | [Xtab: Cross-table pretraining for tabular transformers](https://proceedings.mlr.press/v202/zhu23k.html) | ICML               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/BingzhaoZhu/XTab) |
| 2023 | Meta-Transformer | [Meta-transformer: A unified framework for multimodal learning](https://arxiv.org/abs/2307.10802) | CoRR               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://kxgong.github.io/meta_transformer/) |
| 2023 | Binder           | [Binding language models in symbolic languages](https://openreview.net/forum?id=lH1PV42cbF) | ICLR               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/xlang-ai/Binder) |
| 2023 | CAAFE            | [Large language models for automated data science: Introducing caafe for context-aware automated feature engineering](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c2df4c35cdbee764ebb9e9d0acd5197-Abstract-Conference.html) | NeurIPS            | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/noahho/CAAFE) |
| 2023 | TaPTaP           | [Generative table pre-training empowers models for tabular prediction](https://openreview.net/forum?id=3gdG9upo7e) | EMNLP              | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/ZhangTP1996/TapTap) |
| 2023 | TabLLM           | [Tabllm: few-shot classification of tabular data with large language models](https://proceedings.mlr.press/v206/hegselmann23a.html) | AISTATS            | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/clinicalml/TabLLM) |
| 2023 | UniPredict       | [Unipredict: Large language models are universal tabular predictors](https://arxiv.org/abs/2310.03266) | CoRR               |                                                              |
| 2023 | TablEye          | [Tableye: Seeing small tables through the lens of images](https://arxiv.org/abs/2307.02491) | CoRR               |                                                              |
| 2022 |                  | [Revisiting pretraining objectives for tabular deep learning](https://arxiv.org/abs/2207.03208) | CoRR               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/puhsu/tabular-dl-pretrain-objectives) |
| 2022 | SEFS             | [Self-supervision enhanced feature selection with correlated gates](https://openreview.net/forum?id=oDFvtxzPOx) | ICLR               | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/chl8856/SEFS) |
| 2022 | MET              | [MET: masked encoding for tabular data](https://arxiv.org/abs/2206.08564) | CoRR               |                                                              |
| 2022 | SAINT            | [SAINT: Improved neural networks for tabular data via row attention and contrastive pre-training](https://openreview.net/forum?id=FiyUTAy4sB8) | NeurIPS WS         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/somepago/saint) |
| 2022 | SCARF            | [Scarf: Self-supervised contrastive learning using random feature corruption](https://openreview.net/forum?id=CuV_qYkmKb3) | ICLR               |                                                              |
| 2022 | Stab             | [Stab: Self-supervised learning for tabular data](https://openreview.net/forum?id=EfR55bFcrcI) | NeurIPS WS         |                                                              |
| 2022 | DEN              | [Distribution embedding networks for generalization from a diverse set of classification tasks](https://openreview.net/forum?id=F2rG2CXsgO) |                    |                                                              |
| 2022 | TransTab         | [Transtab: Learning transferable tabular transformers across tables](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1377f76686d56439a2bd7a91859972f5-Abstract-Conference.html) | NeurIPS            | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/RyanWangZf/transtab) |
| 2022 | Ptab             | [Ptab: Using the pre-trained language model for modeling tabular data](https://arxiv.org/abs/2209.08060) | CoRR               |                                                              |
| 2022 | LIFT             | [LIFT: language-interfaced fine-tuning for non-language machine learning tasks](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4ce7fe1d2730f53cb3857032952cd1b8-Abstract-Conference.html) | NeurIPS            | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/UW-Madison-Lee-Lab/LanguageInterfacedFineTuning) |
| 2021 | SubTab           | [Subtab: Subsetting features of tabular data for self-supervised representation learning](https://proceedings.neurips.cc/paper/2021/hash/9c8661befae6dbcd08304dbf4dcaf0db-Abstract.html) | NeurIPS            | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/AstraZeneca/SubTab) |
| 2021 | DACL             | [Towards domain-agnostic contrastive learning](http://proceedings.mlr.press/v139/verma21a.html) | ICML               |                                                              |
| 2021 | IGTD             | [Converting tabular data into images for deep learning with convolutional neural networks](https://www.nature.com/articles/s41598-021-90923-y) | Scientific reports | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/zhuyitan/IGTD) |
| 2020 | VIME             | [VIME: extending the success of self- and semi-supervised learning to tabular domain](https://proceedings.neurips.cc/paper_files/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html) | NeurIPS            | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/jsyoon0823/VIME) |
| 2020 |                  | [Meta-learning from tasks with heterogeneous attribute spaces](https://proceedings.neurips.cc/paper/2020/hash/438124b4c06f3a5caffab2c07863b617-Abstract.html) | NeurIPS            |                                                              |
| 2020 | TAC              | [A novel method for classification of tabular data using convolutional neural networks](https://www.biorxiv.org/content/10.1101/2020.05.02.074203.abstract) | Biorxiv            |                                                              |
| 2019 | Super-TML        | [Supertml: Two-dimensional word embedding for the precognition on structured tabular data](http://openaccess.thecvf.com/content_CVPRW_2019/html/Precognition/Sun_SuperTML_Two-Dimensional_Word_Embedding_for_the_Precognition_on_Structured_Tabular_CVPRW_2019_paper.html) | CVPR WS            |                                                              |



## General Methods

| Date | Name          | Paper or report                                              | Publication | Code or weights                                              |
| ---: | :------------ | :----------------------------------------------------------- | :---------- | :----------------------------------------------------------- |
| 2026 | Rondo | [Folding Pretrained Tabular Foundation Models](https://arxiv.org/abs/2612.42556) | CoRR | |
| 2026 | PICS | [Portable In-Context Sets for Tabular Foundation Models via Derivative-Free Evolutionary Prototype Generation](https://arxiv.org/abs/2612.35368) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/oroelipas/PICS) |
| 2026 | XPFN | [XPFN: Learning Zero-Shot Tabular Prediction and Explanation from Prior-Sampled Response Functions](https://arxiv.org/abs/2612.34571) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/ruid7181/XPFN) |
| 2026 |  | [The Supervision Ladder for Tabular Foundation Models](https://arxiv.org/abs/2612.28081) | CoRR | |
| 2026 | TabPFN (label ranking) | [Training-Free Label Ranking with Tabular Foundation Models](https://arxiv.org/abs/2612.27505) | CoRR | |
| 2026 |  | [Looking One Row Ahead: Posterior Uncertainty within Tabular Foundation Models](https://arxiv.org/abs/2612.26375) | CoRR | |
| 2026 | TACO | [End-to-End Compression for Tabular Foundation Models](https://arxiv.org/abs/2602.05649) | ICML | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/machinelearningnuremberg/TACO) |
| 2026 | LimiX-2M | [LimiX-2M: Mitigating Low-Rank Collapse and Attention Bottlenecks in Tabular Foundation Models](https://arxiv.org/abs/2606.04485) | ICML | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/limix-ldm-ai/LimiX) |
| 2026 | TabSwift | [TabSwift: An Efficient Tabular Foundation Model with Row-Wise Attention](https://arxiv.org/abs/2606.07345) | ICML | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LAMDA-Tabular/TabSwift) |
| 2026 | TabICLv2 | [TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model](https://arxiv.org/abs/2602.11139) | ICML | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/soda-inria/tabicl) |
| 2026 | Relatron | [Relatron: Automating Relational Machine Learning over Relational Databases](https://openreview.net/forum?id=59avbH4HnU) | ICLR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/amazon-science/Automating-Relational-Machine-Learning) |
| 2026 | CausalFM | [Foundation Models for Causal Inference via Prior-Data Fitted Networks](https://openreview.net/forum?id=d2L1ndOKjq) | ICLR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yccm/CausalFM) |
| 2026 | iLTM | [iLTM: Integrated Large Tabular Model](https://arxiv.org/abs/2511.15941) | KDD | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/AI-sandbox/iLTM) |
| 2026 | MultiModalPFN | [MultiModalPFN: Extending Prior-Data Fitted Networks for Multimodal Tabular Learning](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_MultiModalPFN_Extending_Prior-Data_Fitted_Networks_for_Multimodal_Tabular_Learning_CVPR_2026_paper.html) | CVPR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/too-z/MultiModalPFN) |
| 2026 | TabDPT-Turbo | [TabDPT-Turbo: Efficient In-Context Learning for Tabular Prediction](https://arxiv.org/abs/2608.01400) | ICML WS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/layer6ai-labs/TabDPT-inference) |
| 2026 | IPFN* | [Predict and Intervene: What Interventional Training Adds to a Tabular Foundation Model](https://arxiv.org/abs/2612.22012) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/andrijaster/IPFN) |
| 2026 | Causilo 1.5 | [Causilo 1.5 Technical Report](https://arxiv.org/abs/2612.08668) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/nums-ai/causilo) |
| 2026 | FirePFN | [FirePFN: Fast In-Context Representation Encoding For Scaling Tabular PFNs](https://arxiv.org/abs/2612.05628) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LUH-AI/FirePFN) |
| 2026 | EpICL | [EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference](https://arxiv.org/abs/2612.04473) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/ElSacho/EpICL) |
| 2026 | Lattice / Lattice-MT | [Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems](https://arxiv.org/abs/2612.02229) | CoRR | [Single-target](https://github.com/hachure-ai/Lattice) / [Multi-target](https://github.com/hachure-ai/Lattice-MT) |
| 2026 | InducedTFM | [InducedTFMs: A Family of Sub-Quadratic Tabular Foundation Models Using Induced Attention](https://arxiv.org/abs/2611.32504) | CoRR |  |
| 2026 | Seldon | [Seldon TFM family: Seldon-Mini, Seldon and Seldon+](https://arxiv.org/abs/2611.32257) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Neuralk-AI/neuralk_oss) |
| 2026 | WeightedPFN* | [Tabular Foundation Models for Weighted Regression and Classification](https://arxiv.org/abs/2611.29789) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/xiajunwen1007/WeightedPFN) |
| 2026 | Kumo Tabular | [NVIDIA Kumo Tabular: Pushing the Accuracy-Efficiency Frontier for Tabular Prediction](https://arxiv.org/abs/2611.23001) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/NVIDIA/structured-data-models) |
| 2026 | TabAbax | [TabAbax: A Tabular Foundation Model Technical Report](https://arxiv.org/abs/2611.00562) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/tababax-research/TabAbax) |
| 2026 | TICL³ | [Interpretable by Design Tabular Prediction via In-Context Local Linear Learning](https://arxiv.org/abs/2610.39506) | CoRR |  |
| 2026 | FTFM | [FTFM: Factorized Tabular Foundation Models](https://arxiv.org/abs/2610.25558) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/machinelearningnuremberg/ftfm-official) |
| 2026 | OrionMoE-v1.0 | [OrionMoE-v1.0: A Mixture-of-Experts Foundation Model for Tabular In-Context Learning](https://arxiv.org/abs/2610.20418) | CoRR |  |
| 2026 | Tab-Loop | [Recurrent In-Context Learning for Tabular Foundation Models](https://arxiv.org/abs/2610.14998) | CoRR |  |
| 2026 | Retro | [Thinking in Depth: Retrospective Inference for Tabular Foundation Models](https://arxiv.org/abs/2610.10317) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LAMDA-Tabular/Retro) |
| 2026 | TAFFY | [TAFFY: A Task-Adaptive Tabular Foundation Model with In-Context Diversity](https://arxiv.org/abs/2610.07559) | CoRR |  |
| 2026 | TabFM | [TabFM: A Zero-Shot Foundation Model for Tabular Data](https://arxiv.org/abs/2609.37959) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/google-research/tabfm) |
| 2026 | LoopICL | [LoopICL: Looping a single transformer block to solve tabular tasks](https://arxiv.org/abs/2609.36108) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/amirbalef/loopicl) |
| 2026 | Causilo | [Causilo Technical Report](https://arxiv.org/abs/2609.22866) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/nums-ai/causilo) |
| 2026 | TabPFN-3.5 | [TabPFN-3.5: Technical Report](https://arxiv.org/abs/2609.17895) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/TabPFN) |
| 2026 | LimiX-2 | [LimiX-2: A Contextual Mechanism Network Towards General Structured-Data Intelligence](https://arxiv.org/abs/2609.17488) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/limix-ldm-ai/LimiX) |
| 2026 | Mitra-v2 | [Mitra-v2 Technical Report](https://arxiv.org/abs/2609.04540) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://huggingface.co/autogluon/mitra-finetune) |
| 2026 | Xiaomi-TabLDM | [Xiaomi-TabLDM: A Tabular Foundation Model Technical Report](https://arxiv.org/abs/2609.03880) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/xiaomi-research/xiaomi-tabldm) |
| 2026 | SOMTab | [SOMTab: Set-Order Mamba for Efficient Tabular In-Context Learning](https://arxiv.org/abs/2608.27882) | CoRR |  |
| 2026 | EXAONE Tabular 1.0 | [EXAONE Tabular 1.0: Technical Report](https://arxiv.org/abs/2608.25774) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LGAI-Research/EXAONE-Tabular) |
| 2026 | TabH2O | [TabH2O: A Unified Foundation Model for Tabular Prediction](https://arxiv.org/abs/2605.18383) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/h2oai/h2ofm) |
| 2026 | TabPFN-3 | [TabPFN-3: Technical Report](https://arxiv.org/abs/2605.13986) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/TabPFN) |
| 2026 | LightPFN 2 | [LightPFN 2: Hub-and-Spoke In-Context Learning for Tables with Millions of Rows](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf) | Technical report | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/GioOtto/LightPFN) |
| 2026 | TabSil 1.5 | [TabSil 1.5: Reproducing a Tabular Foundation Model from Published Methods](https://github.com/Aiden-Jeon/tabsil/blob/main/docs/tabsil-1-5-report.pdf) | Technical report | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Aiden-Jeon/tabsil) |
| 2026 | TabPFN-4 (preview) | [TabPFN-4: The next step for predictive intelligence](https://priorlabs.ai/technical-reports/tabpfn-4-preview) | Technical report |  |
| 2025 | TabSTAR*         | [TabSTAR: A Tabular Foundation Model for Tabular Data with Text Fields](https://openreview.net/forum?id=FrXHdcTEzE) | NeurIPS        |   [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/alanarazi7/TabSTAR)                           |
| 2025 | Mitra*         | [Mitra: Mixed Synthetic Priors for Enhancing Tabular Foundation Models](https://arxiv.org/abs/2510.21204) | NeurIPS        |   [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://huggingface.co/autogluon/mitra-classifier)                           |
| 2025 | TabDPT*       | [Tabdpt: Scaling tabular foundation models](https://arxiv.org/pdf/2410.18164?) | NeurIPS        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/layer6ai-labs/TabDPT-training) |
| 2025 | EquiTabPFN*   | [Equitabpfn: A targetpermutation equivariant prior fitted networks](https://arxiv.org/abs/2502.06684) | NeurIPS        |     [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/geoalgo/equitabpfn)               |
| 2025 | ConTextTab (SAP-RPT-1-OSS) | [ConTextTab: A Semantics-Aware Tabular In-Context Learner](https://arxiv.org/abs/2506.10707) | NeurIPS | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/SAP-samples/sap-rpt-1-oss) |
| 2025 | TabPFN-2.5 | [TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models](https://arxiv.org/abs/2511.08667) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/TabPFN) |
| 2025 | Orion-MSP | [Orion-MSP: Multi-Scale Sparse Attention for Tabular In-Context Learning](https://arxiv.org/abs/2511.02818) | CoRR | [![Code](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Lexsi-Labs/Orion-MSP) |
| 2025 | Real-TabPFN* | [Real-TabPFN: Improving Tabular Foundation Models via Continued Pre-training With Real-World Data](https://arxiv.org/abs/2507.03971) | CoRR | [Checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier-finetuned-zk73skhh.cpkt) |
| 2025 | LimiX         | [LimiX: Unleashing Structured-Data Modeling Capability for Generalist Intelligence](https://arxiv.org/abs/2509.03505) | CoRR        |   [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/limix-ldm/LimiX/)                           |
| 2025 | Beta*         | [Tabpfn unleashed: A scalable and effective solution to tabular classification problems](https://arxiv.org/abs/2502.02527) | ICML        |  [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/LAMDA-Tabular/BETA)                            |
| 2025 | MotherNet     | [MotherNet: Fast Training and Inference via Hyper-Network Transformers](https://openreview.net/forum?id=6H4jRWKFc3&noteId=qln8G23j4b) | ICLR        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/microsoft/ticl?tab=readme-ov-file#MotherNet) |
| 2025 | TabPFN v2     | [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) | Nature      | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/TabPFN) |
| 2025 | TabForestPFN* | [Fine-tuned in-context learning transformers are excellent tabular data classifiers](https://arxiv.org/abs/2405.13396) | CoRR        |                                                              |
| 2025 | APT*          | [Zero-shot meta-learning for tabular prediction tasks with adversarially pre-trained transformer](https://arxiv.org/abs/2502.04573) | CoRR        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yulun-rayn/APT) |
| 2025 | TabICL*       | [Tabicl: A tabular foundation model for in-context learning on large data](https://arxiv.org/abs/2502.05564) | ICML        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/soda-inria/tabicl) |
| 2025 | *             | [Scalable in-context learning on tabular data via retrieval-augmented large language models](https://arxiv.org/abs/2502.03147) | CoRR        |                                                              |
| 2024 | HyperFast     | [Hyperfast: Instant classification for tabular data](https://ojs.aaai.org/index.php/AAAI/article/view/28988) | AAAI        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/AI-sandbox/HyperFast) |
| 2024 | MIXTUREPFN*   | [Mixture of incontext prompters for tabular pfns](https://arxiv.org/abs/2405.16156) | CoRR        |                                                              |
| 2024 | LoCalPFN*     | [Retrieval & fine-tuning for in-context tabular models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c40daf14d7a6469e65116507c21faeb7-Abstract-Conference.html) | NeurIPS     | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/layer6ai-labs/LoCalPFN) |
| 2024 | LE-TabPFN*    | [Towards localization via data embedding for tabPFN](https://openreview.net/forum?id=LFyQyV5HxQ) | NeurIPS WS  |                                                              |
| 2024 | TabFlex*      | [Tabflex: Scaling tabular learning to millions with linear attention](https://openreview.net/forum?id=f8aganC0tN) | NeurIPS WS  |                                                              |
| 2024 | *             | [Exploration of autoregressive models for in-context learning on tabular data](https://openreview.net/forum?id=4dOJ0PRY7R) | NeurIPS WS  |                                                              |
| 2024 | TabuLa-8B     | [Large scale transfer learning for tabular data via language modeling](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4fd5cfd2e31bebbccfa5ffa354c04bdc-Abstract-Conference.html) | NeurIPS     | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/mlfoundations/rtfm) |
| 2024 | GTL           | [From supervised to generative: A novel paradigm for tabular deep learning with large language models](https://dl.acm.org/doi/abs/10.1145/3637528.3671975) | KDD         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/microsoft/Industrial-Foundation-Models) |
| 2024 | MediTab       | [Meditab: Scaling medical tabular data predictors via data consolidation, enrichment, and refinement](https://www.ijcai.org/proceedings/2024/0670.pdf) | IJCAI       |                                                              |
| 2023 | TabPTM        | [Training-free generalization on heterogeneous tabular data via meta-representation](https://arxiv.org/abs/2311.00055) | CoRR        |                                                              |
| 2023 | TabPFN        | [Tabpfn: A transformer that solves small tabular classification problems in a second](https://openreview.net/forum?id=cp5PvcI6w8_) | ICLR        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/TabPFN) |

\* marks a TabPFN variant. Some variants require fine-tuning on downstream tasks.

### Additional model releases

- **Inpriora** · [Model card](https://huggingface.co/ai-for-data/inpriora) · [Code](https://github.com/ai-for-data/inpriora)
- **TabDPT v1.3** · [Release notes](https://github.com/layer6ai-labs/TabDPT-inference/releases/tag/v1.3.0) · [Code](https://github.com/layer6ai-labs/TabDPT-inference)
- **Nori** · [Software record](https://zenodo.org/records/20710462) · [Code](https://github.com/Synthefy/synthefy-nori)
- **TabPFN-2.6** · [Model card](https://huggingface.co/Prior-Labs/tabpfn_2_6) · [Code](https://github.com/PriorLabs/TabPFN)


## Ensemble Methods

| Date | Name          | Paper                                                        | Publication | Code                                                         |
| ---: | :------------ | :----------------------------------------------------------- | :---------- | :----------------------------------------------------------- |
| 2026 | MMView | [Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning](https://arxiv.org/abs/2612.40043) | CoRR | |
| 2025 |   TabM    | [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/yandex-research/tabm) |
| 2025 | TabPFN v2 | [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) | Nature      | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/TabPFN) |
| 2025 |   Beta    | [Tabpfn unleashed: A scalable and effective solution to tabular classification problems](https://arxiv.org/abs/2502.02527) | CoRR        |    |
| 2025 | LLM-Boost, PFN-Boost | [Transformers Boost the Performance of Decision Trees on Tabular Data across Sample Sizes](https://arxiv.org/abs/2502.02672) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/MayukaJ/LLM-Boost) |
| 2024 | HyperFast | [Hyperfast: Instant classification for tabular data](https://ojs.aaai.org/index.php/AAAI/article/view/28988) | AAAI        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/AI-sandbox/HyperFast) |
| 2024 |  GRANDE   | [GRANDE: gradient-based decision tree ensembles for tabular data](https://openreview.net/forum?id=XEFWBxi075) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/s-marton/GRANDE) |
| 2023 |   TabPTM    | [Training-free generalization on heterogeneous tabular data via meta-representation](https://arxiv.org/abs/2311.00055) |        CoRR         |    |
| 2023 |   TabPFN    | [Tabpfn: A transformer that solves small tabular classification problems in a second](https://openreview.net/forum?id=cp5PvcI6w8_) | ICLR        | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/PriorLabs/TabPFN) |
| 2020 | TabTransformer | [Tabtransformer: Tabular data modeling using contextual embeddings](https://arxiv.org/abs/2012.06678) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/lucidrains/tab-transformer-pytorch) |
| 2020 |  GrowNet  | [Gradient boosting neural networks: Grownet](https://arxiv.org/abs/2002.07971) |        CoRR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/sbadirli/GrowNet) |
| 2020 |   NODE    | [Neural oblivious decision ensembles for deep learning on tabular data](https://openreview.net/forum?id=r1eiu2VtwH) |        ICLR         | [![Static Badge](https://badgen.net/badge/color/Code/black?label=)](https://github.com/Qwicen/node) |



## Extensions

> **Clustering**

- [Interpretable Deep Clustering for Tabular Data](https://proceedings.mlr.press/v235/svirsky24a.html)
- [Tabledc: Deep clustering for tabular data](https://arxiv.org/abs/2405.17723)
- [Weight-Informed Self-Explaining Clustering for Mixed-Type Tabular Data](https://arxiv.org/abs/2604.05857)
- ...

> **Anomaly Detection**

- [SPOT-FM: A Zero-Shot Hypothesis Test for Tabular Anomalies via In-Context Synthetic Contrasts](https://arxiv.org/abs/2612.41767)
- [From Zero to Hero: Advancing Zero-Shot Foundation Models for Tabular Outlier Detection](https://openreview.net/forum?id=wjpdXrHxUi) [[Code](https://github.com/psorus/Outformer)]
- [RFOD: Random Forest-based Outlier Detection for Mixed-Type Tabular Data](https://ieeexplore.ieee.org/abstract/document/11629329/) [[Code](https://github.com/YihaoAng/RFOD)]
- [ReTabAD: A Benchmark for Restoring Semantic Context in Tabular Anomaly Detection](https://openreview.net/forum?id=UFwgg44VZq)
- [uLEAD-TabPFN: Uncertainty-aware Dependency-based Anomaly Detection with TabPFN](https://arxiv.org/abs/2604.20255)
- [Anomaly detection for tabular data with internal contrastive learning](https://openreview.net/forum?id=_hszZbt46bT)
- [Adbench: Anomaly detection benchmark](https://proceedings.neurips.cc/paper_files/paper/2022/hash/cf93972b116ca5268827d575f2cc226b-Abstract-Datasets_and_Benchmarks.html)
- [Anomaly detection of tabular data using llms](https://arxiv.org/abs/2406.16308)
- [Anomaly Detection with Variance Stabilized Density Estimation](https://arxiv.org/abs/2306.00582)
- [Transductive and Inductive Outlier Detection with Robust Autoencoders](https://openreview.net/forum?id=UkA5dZs5mP)
- ...

> **Tabular Generation**

- [TabJEPA: Learning Whom to Match for Synthetic Tabular Generation](https://arxiv.org/abs/2612.44082)
- [NIFTSy: Combining Private Tabular Synthesis with Context-Aware Language Model-Generated Text](https://arxiv.org/abs/2612.27110) [[Code](https://github.com/gdiaz95/Synthetic_data_generation_llm)]
- [Active Tabular Augmentation via Policy-Guided Diffusion Inpainting](https://arxiv.org/abs/2605.10315) [[Code](https://github.com/oooranz/TAP)]
- [AugMask: Training Diffusion Models on Incomplete Tabular Data via Stochastic Augmentation and Masking](https://arxiv.org/abs/2606.03347) 
- [GATD: Geometry-Aware Tabular Diffusion](https://arxiv.org/abs/2606.02607)
- [Using maximal information auxiliary variables to improve synthetic data generation based on TabPFN foundation models](https://openreview.net/forum?id=6PkiUAcTWF)
- [TabSCM: A Practical Framework for Generating Realistic Tabular Data](https://arxiv.org/abs/2604.22337)
- [Synthetic Tabular Generators Fail to Preserve Behavioral Fraud Patterns: A Benchmark on Temporal, Velocity, and Multi-Account Signals](https://arxiv.org/abs/2604.13125)
- [Codi: Co-evolving contrastive diffusion models for mixed-type tabular synthesis](http://proceedings.mlr.press/v202/lee23i.html)
- [Causality for tabular data synthesis: A high-order structure causal benchmark framework](https://arxiv.org/abs/2406.08311)
- [Generating new concepts with hybrid neuro-symbolic models](https://arxiv.org/abs/2003.08978)
- ...

> **Interpretability**

- [Learning Instance-Specific Neural Decision Trees with Hypernetworks](https://arxiv.org/abs/2612.39928) [[Code](https://github.com/simonepiaggesi/hndt)]
- [When Stable Explanations Disagree: Disentangling Within-Model an Cross-Model Shap Feature Ranking Stability in Tabular Classification](https://arxiv.org/abs/2612.21520)
- [Is One Layer Enough? Understanding Inference Dynamics in Tabular Foundation Models](https://openreview.net/forum?id=IxpVGcg39J) [[Code](https://github.com/amirbalef/is_one_layer_enough)]
- [Tabnet: Attentive interpretable tabular learning](https://ojs.aaai.org/index.php/AAAI/article/view/16826)
- [Tabtransformer: Tabular data modeling using contextual embeddings](https://arxiv.org/abs/2012.06678)
- [Revisiting deep learning models for tabular data](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html)
- [Neural oblivious decision ensembles for deep learning on tabular data](https://openreview.net/forum?id=r1eiu2VtwH)
- ...

> **Open-Environment Tabular Machine Learning**

- [TFM as Policy: Learning to Act in Context with Tabular Foundation Models](https://arxiv.org/abs/2612.21758)
- [Mitigating Label Shift in Tabular In-Context Learning via Test-Time Posterior Adjustment](https://arxiv.org/abs/2605.04363) [[Code](https://github.com/seunghan96/DistPFN)]
- [Prior-free Tabular Test-time Adaptation](https://openreview.net/forum?id=BgSDPE24pa) [[Code](https://github.com/rundohe/PFT3A)]
- [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210)	
- [Driftresilient tabpfn: In-context learning temporal distribution shifts on tabular data](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b2e2774c8e76afe191b5bf518f5cb727-Abstract-Conference.html)
- [Benchmarking Distribution Shift in Tabular Data with TableShift](https://arxiv.org/abs/2312.07577)
- [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks](https://arxiv.org/abs/2406.19380)
- [Understanding the limits of deep tabular methods with temporal shift](https://arxiv.org/abs/2502.20260)
- [Feature-aware Modulation for Learning from Temporal Tabular Data](https://openreview.net/forum?id=88MXvVn5dl)
- ...

> **Multi-modal Learning with Tabular Data**

- [Best of both worlds: Multimodal contrastive learning with tabular and imaging data](http://openaccess.thecvf.com/content/CVPR2023/html/Hager_Best_of_Both_Worlds_Multimodal_Contrastive_Learning_With_Tabular_and_CVPR_2023_paper.html)
- [Tabular insights, visual impacts: Transferring expertise from tables to images](https://proceedings.mlr.press/v235/jiang24h.html)
- [Tip: Tabular-image pre-training for multimodal classification with incomplete data](https://arxiv.org/abs/2407.07582)
- ...

> **Tabular Understanding**

- [TableOrder: Rethinking Cell Ordering for Table Understanding in Large Language Models](https://arxiv.org/abs/2612.44254)
- [CroTab: Cross-Rendering Self-Distillation for Robust Table Reasoning](https://arxiv.org/abs/2612.43552)
- [Provenance-Verified Training Signals for Executable Table Reasoning](https://arxiv.org/abs/2612.37298)
- [TaTToo: Tool-Grounded Thinking PRM for Test-Time Scaling in Tabular Reasoning](https://openreview.net/forum?id=zc1ezBrr5m)
- [TableMaster: A Recipe to Advance Table Understanding with Language Models](https://openreview.net/forum?id=YyPZPrPjQD)
- [TableDART: Dynamic Adaptive Multi-Modal Routing for Table Understanding](https://openreview.net/forum?id=4aZTiLH3fm) [[Code](https://github.com/xiaobo-xing/TableDART)]
- [Same Content, Different Representations: A Controlled Study for Table QA](https://openreview.net/forum?id=QTgx2ThiAb)
- [V-tableR1: Process-Supervised Multimodal Table Reasoning with Critic-Guided Policy Optimization](https://arxiv.org/abs/2604.20755)
- [INDOTABVQA: A Benchmark for Cross-Lingual Table Understanding in Bahasa Indonesia Documents](https://arxiv.org/abs/2604.11970)
- [Tablebank: Table benchmark for image-based table detection and recognition](https://arxiv.org/abs/1903.01949)
- [Multimodalqa: Complex question answering over text, tables and images](https://arxiv.org/abs/2104.06039)
- [Donut: Document understanding transformer without ocr](https://arxiv.org/abs/2111.15664)
- [Monkey: Image resolution and text label are important things for large multi-modal models](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Monkey_Image_Resolution_and_Text_Label_Are_Important_Things_for_CVPR_2024_paper.pdf)
- [mPLUG-DocOwl: Modularized multimodal large language model for document understanding](https://arxiv.org/pdf/2307.02499)
- [Tabpedia: Towards comprehensive visual table understanding with concept synergy](https://proceedings.neurips.cc/paper_files/paper/2024/file/0d97fe65d7a1dc12a05642d9fa4cd578-Paper-Conference.pdf)
- [Compositional Condition Question Answering in Tabular Understanding](https://openreview.net/pdf?id=aXU48nrA2v)
- [Multimodal Tabular Reasoning with Privileged Structured Information](https://openreview.net/forum?id=AuBSUgFVgq)
- [REFOCUS: Visual Editing as a Chain of Thought for Structured Image Understanding](https://arxiv.org/abs/2501.05452)
- ...

Please refer to [Awesome-Tabular-LLMs](https://github.com/SpursGoZmy/Awesome-Tabular-LLMs) for more information.



## Workshops

- [Table Representation Learning Workshop @ NeurIPS 2022](https://neurips.cc/virtual/2022/workshop/49995)
- [Table Representation Learning Workshop @ NeurIPS 2023](https://neurips.cc/virtual/2023/workshop/66546)
- [Table Representation Learning Workshop @ NeurIPS 2024](https://table-representation-learning.github.io/)
- [Table Representation Learning Workshop @ ACL 2025](https://table-representation-learning.github.io/ACL2025/)
- [DExLLM workshop @ ICDE'25](https://advanced-recommender-systems.github.io/Data-meets-LLMs/)
- [LLM + Vector Data @ ICDE 2025](https://llmvdb.github.io/)
- [Data-AI Systems (DAIS) @ ICDE 2025](https://dais-workshop-icde.github.io/)
- [Frontiers of DE & AI @ ICDE 2025](https://fdea-workshop.github.io/)
- [Foundation Models for Structured Data (FMSD) @ ICML 2025](https://icml-structured-fm-workshop.github.io/2025/)
- [Deep Representation Learning for Tabular Data @ AAAI 2026](https://lamda-tabular.github.io/)
- [Foundation Models for Structured Data (FMSD) @ ICML 2026](https://icml.cc/virtual/2026/workshop/54066)



## Acknowledgment

This repo is modified from [TALENT](https://github.com/LAMDA-Tabular/TALENT).

## Correspondence

This repo is developed and maintained by [Jun-Peng Jiang](https://www.lamda.nju.edu.cn/jiangjp/), [Si-Yang Liu](https://www.lamda.nju.edu.cn/liusy/), [Hao-Run Cai](https://www.lamda.nju.edu.cn/caihr/), [Qile Zhou](https://www.lamda.nju.edu.cn/zhouql/), and [Han-Jia Ye](https://www.lamda.nju.edu.cn/yehj/). If you have any questions, please feel free to contact us by opening new issues or email:

- Jun-Peng Jiang: jiangjp@lamda.nju.edu.cn
- Si-Yang Liu: liusy@lamda.nju.edu.cn
- Hao-Run Cai: caihr@lamda.nju.edu.cn
- Qile Zhou: zhouql@lamda.nju.edu.cn
- Han-Jia Ye: yehj@lamda.nju.edu.cn
