# Failure shortlist (pick 2-3 for the report + video, diagnose the ROOT CAUSE)

## Q01 [Base] factual - low faithfulness 0.00; format violation

**Q:** What is the primary motivation behind designing the Intelligent Knowledge Store (IKS)?

**max_sim:** 0.776 | gold retrieved: True

**Raw answer:**

> The primary motivation behind designing the Intelligent Knowledge Store (IKS) is to accelerate exact nearest neighbor search for Retrieval-Augmented Generation (RAG) applications, thereby reducing the end-to-end inference time and improving the overall performance of RAG systems.

- unsupported claim (support 0.0): The primary motivation behind designing the Intelligent Knowledge Store (IKS) is to accelerate exact nearest neighbor search for Retrieval-Augmented Generation (RAG) applications, thereby reducing the

**Retrieved:** P02_C006(Introduction, 0.78), P02_C005(Introduction, 0.72), P02_C004(Introduction, 0.65), P02_C000(Abstract, 0.64), P08_C014(Introduction, 0.64)

## Q02 [Base] factual - low faithfulness 0.00; format violation

**Q:** What does the LASAGNA paper's ethics statement say about the data used in the study?

**max_sim:** 0.689 | gold retrieved: True

**Raw answer:**

> The LASAGNA paper's ethics statement states that it is an evaluation framework operating over publicly released retrieval benchmarks; no human subjects, personal data, or private corpora were used.

- unsupported claim (support 0.0): The LASAGNA paper's ethics statement states that it is an evaluation framework operating over publicly released retrieval benchmarks; no human subjects, personal data, or private corpora were used.

**Retrieved:** P07_C033(Conclusion, 0.61), P07_C034(Conclusion, 0.69), P07_C032(Conclusion, 0.58), P07_C011(Method, 0.61), P07_C007(Introduction, 0.57)

## Q02 [LoRA] factual - low faithfulness 0.00

**Q:** What does the LASAGNA paper's ethics statement say about the data used in the study?

**max_sim:** 0.689 | gold retrieved: True

**Raw answer:**

> The LASAGNA paper's ethics statement states that it is an evaluation framework operating over publicly released retrieval benchmarks [P07, Conclusion].

- unsupported claim (support 0.057): The LASAGNA paper's ethics statement states that it is an evaluation framework operating over publicly released retrieval benchmarks [P07, Conclusion].

**Retrieved:** P07_C033(Conclusion, 0.61), P07_C034(Conclusion, 0.69), P07_C032(Conclusion, 0.58), P07_C011(Method, 0.61), P07_C007(Introduction, 0.57)

## Q04 [Base] section - low faithfulness 0.00; format violation

**Q:** According to 'The Pitfalls of Defining Hallucination', how should a metaphor like 'wall-to-wall sunshine' in a weather report be treated?

**max_sim:** 0.774 | gold retrieved: True

**Raw answer:**

> According to 'The Pitfalls of Defining Hallucination', a metaphor like "wall-to-wall sunshine" in a weather report should be considered truthful rather than a hallucination, as it reflects the actual conditions described in the report.

- unsupported claim (support 0.0): According to 'The Pitfalls of Defining Hallucination', a metaphor like "wall-to-wall sunshine" in a weather report should be considered truthful rather than a hallucination, as it reflects the actual 

**Retrieved:** P37_C012(Limitations, 0.77), P37_C020(Limitations, 0.75), P37_C006(Method, 0.74), P37_C011(Limitations, 0.74), P37_C022(Conclusion, 0.71)

## Q04 [LoRA] section - low faithfulness 0.00

**Q:** According to 'The Pitfalls of Defining Hallucination', how should a metaphor like 'wall-to-wall sunshine' in a weather report be treated?

**max_sim:** 0.774 | gold retrieved: True

**Raw answer:**

> According to 'The Pitfalls of Defining Hallucination', a metaphor like "wall-to-wall sunshine" in a weather report should be considered truthful (i.e., well matched) rather than classified as a (3a-type) hallucination due to a narrowly semantic analysis [P37, Limitations].

- unsupported claim (support 0.136): According to 'The Pitfalls of Defining Hallucination', a metaphor like "wall-to-wall sunshine" in a weather report should be considered truthful (i.e., well matched) rather than classified as a (3a-ty

**Retrieved:** P37_C012(Limitations, 0.77), P37_C020(Limitations, 0.75), P37_C006(Method, 0.74), P37_C011(Limitations, 0.74), P37_C022(Conclusion, 0.71)

## Q05 [Base] factual - low faithfulness 0.00; format violation

**Q:** In the LR-LoRA ablation, how does learning the bandwidth parameters (alpha, omega) compare with keeping omega fixed?

**max_sim:** 0.784 | gold retrieved: True

**Raw answer:**

> LR-LoRA produces heterogeneous per-layer stable rank, whereas LR-LoRA with fixed ω yields a uniform increase in stable rank across layers.

- unsupported claim (support 0.0): LR-LoRA produces heterogeneous per-layer stable rank, whereas LR-LoRA with fixed ω yields a uniform increase in stable rank across layers.

**Retrieved:** P26_C024(Method, 0.78), P26_C018(Experiments, 0.75), P26_C015(Experiments, 0.74), P17_C022(Method, 0.73), P14_C021(Results, 0.78)

## Q05 [LoRA] factual - false refusal

**Q:** In the LR-LoRA ablation, how does learning the bandwidth parameters (alpha, omega) compare with keeping omega fixed?

**max_sim:** 0.784 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P26_C024(Method, 0.78), P26_C018(Experiments, 0.75), P26_C015(Experiments, 0.74), P17_C022(Method, 0.73), P14_C021(Results, 0.78)

## Q06 [Base] factual - low faithfulness 0.00; format violation

**Q:** In Debate-Augmented RAG, what does the Proponent Agent do when the current query is reasonable and its retrieved results are sufficient?

**max_sim:** 0.805 | gold retrieved: True

**Raw answer:**

> The Proponent Agent in Debate-Augmented RAG keeps the current query unchanged when the current query Qj is reasonable and its retrieved results CQj are sufficient. This is represented by the operation Tp : Qj+1 = Qj (5).

- unsupported claim (support 0.0): The Proponent Agent in Debate-Augmented RAG keeps the current query unchanged when the current query Qj is reasonable and its retrieved results CQj are sufficient.
- unsupported claim (support 0.0): This is represented by the operation Tp : Qj+1 = Qj (5).

**Retrieved:** P32_C012(Related Work, 0.80), P32_C014(Related Work, 0.77), P32_C004(Introduction, 0.78), P32_C007(Related Work, 0.78), P32_C013(Related Work, 0.76)

## Q06 [LoRA] factual - low faithfulness 0.00

**Q:** In Debate-Augmented RAG, what does the Proponent Agent do when the current query is reasonable and its retrieved results are sufficient?

**max_sim:** 0.805 | gold retrieved: True

**Raw answer:**

> The Proponent Agent in Debate-Augmented RAG keeps the current query Qj unchanged, as defined by the operation Tp: Qj+1 = Qj [P32, Related Work].

- unsupported claim (support 0.18): The Proponent Agent in Debate-Augmented RAG keeps the current query Qj unchanged, as defined by the operation Tp: Qj+1 = Qj [P32, Related Work].

**Retrieved:** P32_C012(Related Work, 0.80), P32_C014(Related Work, 0.77), P32_C004(Introduction, 0.78), P32_C007(Related Work, 0.78), P32_C013(Related Work, 0.76)

## Q07 [Base] section - low faithfulness 0.00; format violation

**Q:** What does '+GA' refer to in LoRA-GA?

**max_sim:** 0.670 | gold retrieved: True

**Raw answer:**

> '+GA' refers to gradient approximation, where A and B are initialized using orthogonal matrices derived from singular value decomposition.

- unsupported claim (support 0.0): '+GA' refers to gradient approximation, where A and B are initialized using orthogonal matrices derived from singular value decomposition.

**Retrieved:** P14_C021(Results, 0.66), P14_C018(Results, 0.67), P14_C019(Results, 0.67), P14_C020(Results, 0.64), P14_C009(Method, 0.66)

## Q07 [LoRA] section - low faithfulness 0.00

**Q:** What does '+GA' refer to in LoRA-GA?

**max_sim:** 0.670 | gold retrieved: True

**Raw answer:**

> '+GA' refers to gradient approximation, where A and B are initialized using orthogonal matrices derived from singular value decomposition [P14, Method].

- unsupported claim (support 0.029): '+GA' refers to gradient approximation, where A and B are initialized using orthogonal matrices derived from singular value decomposition [P14, Method].

**Retrieved:** P14_C021(Results, 0.66), P14_C018(Results, 0.67), P14_C019(Results, 0.67), P14_C020(Results, 0.64), P14_C009(Method, 0.66)

## Q08 [Base] factual - low faithfulness 0.00; format violation

**Q:** How does Circular Convolution Adaptation (C3A) improve upon Low-Rank Adaptation (LoRA)?

**max_sim:** 0.899 | gold retrieved: True

**Raw answer:**

> Circular Convolution Adaptation (C3A) improves upon Low-Rank Adaptation (LoRA) by achieving high-rank adaptation with enhanced performance and better computational and memory utilization. Unlike LoRA, which relies on low-rank matrices A and B to represent weight changes and is limited by the rank of the delta weight, C3A uses circular convolution kernels ∆w to adapt to the downstream task. This allows C3A to dynamically select the appropriate rank for the delta weight without being constrained by the number of learnable parameters. Additionally, C3A's block-wise circular matrix representation (C(blk)(∆w)) enables efficient computation and memory usage, making it particularly suitable for large-scale models. Experimental results demonstrate that C3A consistently outperforms LoRA and its variants across various fine-tuning tasks, showcasing its scalability and robustness across different d

- unsupported claim (support 0.0): Circular Convolution Adaptation (C3A) improves upon Low-Rank Adaptation (LoRA) by achieving high-rank adaptation with enhanced performance and better computational and memory utilization.
- unsupported claim (support 0.0): Unlike LoRA, which relies on low-rank matrices A and B to represent weight changes and is limited by the rank of the delta weight, C3A uses circular convolution kernels ∆w to adapt to the downstream t
- unsupported claim (support 0.0): This allows C3A to dynamically select the appropriate rank for the delta weight without being constrained by the number of learnable parameters.
- unsupported claim (support 0.0): Additionally, C3A's block-wise circular matrix representation (C(blk)(∆w)) enables efficient computation and memory usage, making it particularly suitable for large-scale models.
- unsupported claim (support 0.0): Experimental results demonstrate that C3A consistently outperforms LoRA and its variants across various fine-tuning tasks, showcasing its scalability and robustness across different data and model sca

**Retrieved:** P23_C000(Abstract, 0.90), P23_C010(Method, 0.83), P23_C024(Method, 0.83), P23_C008(Method, 0.82), P15_C034(Method, 0.84)

## Q08 [LoRA] factual - low faithfulness 0.00

**Q:** How does Circular Convolution Adaptation (C3A) improve upon Low-Rank Adaptation (LoRA)?

**max_sim:** 0.899 | gold retrieved: True

**Raw answer:**

> Circular Convolution Adaptation (C3A) improves upon Low-Rank Adaptation (LoRA) by achieving high-rank adaptation with enhanced performance and excelling in both computational power and memory utilization [P23, Abstract]. Unlike LoRA, which relies on low-rank matrices A and B to represent weight changes and is limited by the intrinsic low-rank characteristic, C3A utilizes circular convolution kernels ∆w to adapt to the downstream task, thereby dynamically selecting the appropriate rank [P23, Method]. This results in a total trainable parameter count of d1d2 b [P23, Method], which disentangles with the rank of the delta weight [P23, Method], unlike LoRA's linear constraint on the number of learnable parameters [P23, Method]. Additionally, C3A demonstrates superior performance across various fine-tuning tasks [P23, Abstract], outperforming LoRA and its variants [P23, Abstract].

- unsupported claim (support 0.102): Circular Convolution Adaptation (C3A) improves upon Low-Rank Adaptation (LoRA) by achieving high-rank adaptation with enhanced performance and excelling in both computational power and memory utilizat
- unsupported claim (support 0.333): Unlike LoRA, which relies on low-rank matrices A and B to represent weight changes and is limited by the intrinsic low-rank characteristic, C3A utilizes circular convolution kernels ∆w to adapt to the
- unsupported claim (support 0.326): This results in a total trainable parameter count of d1d2 b [P23, Method], which disentangles with the rank of the delta weight [P23, Method], unlike LoRA's linear constraint on the number of learnabl
- unsupported claim (support 0.115): Additionally, C3A demonstrates superior performance across various fine-tuning tasks [P23, Abstract], outperforming LoRA and its variants [P23, Abstract].

**Retrieved:** P23_C000(Abstract, 0.90), P23_C010(Method, 0.83), P23_C024(Method, 0.83), P23_C008(Method, 0.82), P15_C034(Method, 0.84)

## Q09 [Base] factual - low faithfulness 0.00; format violation

**Q:** What is Janus-LoRA, and which conflict in LoRA-based continual learning does it address?

**max_sim:** 0.845 | gold retrieved: True

**Raw answer:**

> Janus-LoRA is a framework proposed to address the stability-plasticity conflict in LoRA-based continual learning. The conflict arises because the composite update created by LoRA's low-rank adaptation process systematically violates orthogonality against the historical knowledge subspace, reintroducing interference and undermining stability. Additionally, enforcing this orthogonality compromises plasticity, disrupting the delicate stability-plasticity trade-off. Janus-LoRA resolves these issues by introducing Gradient Rectification to enforce orthogonality against the historical knowledge subspace and Decoupled Margin Loss to promote feature-level separation, thereby restoring balance between stability and plasticity.

- unsupported claim (support 0.0): Janus-LoRA is a framework proposed to address the stability-plasticity conflict in LoRA-based continual learning.
- unsupported claim (support 0.0): The conflict arises because the composite update created by LoRA's low-rank adaptation process systematically violates orthogonality against the historical knowledge subspace, reintroducing interferen
- unsupported claim (support 0.0): Additionally, enforcing this orthogonality compromises plasticity, disrupting the delicate stability-plasticity trade-off.
- unsupported claim (support 0.0): Janus-LoRA resolves these issues by introducing Gradient Rectification to enforce orthogonality against the historical knowledge subspace and Decoupled Margin Loss to promote feature-level separation,

**Retrieved:** P20_C035(Conclusion, 0.84), P20_C000(Abstract, 0.83), P20_C001(Abstract, 0.84), P20_C029(Experiments, 0.83), P20_C010(Method, 0.83)

## Q09 [LoRA] factual - low faithfulness 0.25

**Q:** What is Janus-LoRA, and which conflict in LoRA-based continual learning does it address?

**max_sim:** 0.845 | gold retrieved: True

**Raw answer:**

> Janus-LoRA is a framework proposed to address the stability-plasticity conflict in LoRA-based continual learning [P20, Conclusion]. This conflict arises because the composite update created by LoRA's low-rank adaptation systematically violates parameter-level orthogonality against the historical knowledge subspace, reintroducing interference and undermining stability [P20, Conclusion]. Additionally, enforcing this orthogonality compromises plasticity, disrupting the delicate stability-plasticity trade-off [P20, Conclusion]. Janus-LoRA resolves these issues by introducing Gradient Rectification to enforce orthogonality against the historical knowledge subspace and Decoupled Margin Loss to promote feature-level separation, thereby restoring balance between stability and plasticity [P20, Conclusion].

- unsupported claim (support 0.001): This conflict arises because the composite update created by LoRA's low-rank adaptation systematically violates parameter-level orthogonality against the historical knowledge subspace, reintroducing i
- unsupported claim (support 0.001): Additionally, enforcing this orthogonality compromises plasticity, disrupting the delicate stability-plasticity trade-off [P20, Conclusion].
- unsupported claim (support 0.008): Janus-LoRA resolves these issues by introducing Gradient Rectification to enforce orthogonality against the historical knowledge subspace and Decoupled Margin Loss to promote feature-level separation,

**Retrieved:** P20_C035(Conclusion, 0.84), P20_C000(Abstract, 0.83), P20_C001(Abstract, 0.84), P20_C029(Experiments, 0.83), P20_C010(Method, 0.83)

## Q10 [Base] factual - low faithfulness 0.00; format violation

**Q:** In the GRAG ablation on WebQSP, what happens when irrelevant entities in retrieved subgraphs are not pruned?

**max_sim:** 0.788 | gold retrieved: True

**Raw answer:**

> When irrelevant entities in retrieved textual subgraphs are not pruned in the GRAG ablation on WebQSP, the performance on WebQSP is worse compared to the variants without retrieval and without graph encoder. This suggests that pruning is crucial, especially in dense graphs, to improve the quality of graph tokens and avoid negative impacts from irrelevant entities.

- unsupported claim (support 0.0): When irrelevant entities in retrieved textual subgraphs are not pruned in the GRAG ablation on WebQSP, the performance on WebQSP is worse compared to the variants without retrieval and without graph e
- unsupported claim (support 0.0): This suggests that pruning is crucial, especially in dense graphs, to improve the quality of graph tokens and avoid negative impacts from irrelevant entities.

**Retrieved:** P10_C026(Discussion, 0.79), P10_C018(Experiments, 0.76), P10_C020(Experiments, 0.75), P10_C022(Experiments, 0.76), P10_C023(Discussion, 0.76)

## Q10 [LoRA] factual - low faithfulness 0.00

**Q:** In the GRAG ablation on WebQSP, what happens when irrelevant entities in retrieved subgraphs are not pruned?

**max_sim:** 0.788 | gold retrieved: True

**Raw answer:**

> When irrelevant entities in retrieved textual subgraphs are not pruned in the GRAG ablation on WebQSP, the performance on WebQSP is worse compared to the w/o Retrieval and w/o Graph Encoder variant [P10, Experiments].

- unsupported claim (support 0.142): When irrelevant entities in retrieved textual subgraphs are not pruned in the GRAG ablation on WebQSP, the performance on WebQSP is worse compared to the w/o Retrieval and w/o Graph Encoder variant [P

**Retrieved:** P10_C026(Discussion, 0.79), P10_C018(Experiments, 0.76), P10_C020(Experiments, 0.75), P10_C022(Experiments, 0.76), P10_C023(Discussion, 0.76)

## Q11 [Base] extract - low faithfulness 0.00

**Q:** What is the main evaluation metric on VTAB-1k in Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning?

**max_sim:** 0.859 | gold retrieved: True

**Raw answer:**

> The main evaluation metric on VTAB-1k in Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning is top-1 accuracy (%), averaged within each group as per [P25, Experiments].

- unsupported claim (support 0.112): The main evaluation metric on VTAB-1k in Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning is top-1 accuracy (%), averaged within each group as per [P25, Experiments].

**Retrieved:** P25_C026(Results, 0.86), P25_C018(Experiments, 0.84), P25_C022(Results, 0.80), P25_C032(Method, 0.81), P25_C021(Results, 0.78)

## Q11 [LoRA] extract - low faithfulness 0.00

**Q:** What is the main evaluation metric on VTAB-1k in Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning?

**max_sim:** 0.859 | gold retrieved: True

**Raw answer:**

> The main evaluation metric on VTAB-1k in Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning is top-1 accuracy (%), as stated in [P25, Results] (page 7).

- unsupported claim (support 0.215): The main evaluation metric on VTAB-1k in Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning is top-1 accuracy (%), as stated in [P25, Results] (page 7).

**Retrieved:** P25_C026(Results, 0.86), P25_C018(Experiments, 0.84), P25_C022(Results, 0.80), P25_C032(Method, 0.81), P25_C021(Results, 0.78)

## Q13 [Base] factual - low faithfulness 0.00; format violation

**Q:** What fine-tuning strategy does Anole use for visual and multimodal generation?

**max_sim:** 0.738 | gold retrieved: True

**Raw answer:**

> Anole [268] utilizes a data-efficient (about 6000 samples) and parameter-efficient (fewer than 40M parameters) fine-tuning strategy to facilitate visual and multimodal generation.

- unsupported claim (support 0.0): Anole [268] utilizes a data-efficient (about 6000 samples) and parameter-efficient (fewer than 40M parameters) fine-tuning strategy to facilitate visual and multimodal generation.

**Retrieved:** P28_C063(Method, 0.74), P28_C006(Introduction, 0.70), P28_C062(Method, 0.70), P28_C009(Related Work, 0.70), P28_C059(Method, 0.67)

## Q13 [LoRA] factual - low faithfulness 0.00

**Q:** What fine-tuning strategy does Anole use for visual and multimodal generation?

**max_sim:** 0.738 | gold retrieved: True

**Raw answer:**

> Anole utilizes a data-efficient and parameter-efficient fine-tuning strategy to facilitate visual and multimodal generation [P28, Method].

- unsupported claim (support 0.189): Anole utilizes a data-efficient and parameter-efficient fine-tuning strategy to facilitate visual and multimodal generation [P28, Method].

**Retrieved:** P28_C063(Method, 0.74), P28_C006(Introduction, 0.70), P28_C062(Method, 0.70), P28_C009(Related Work, 0.70), P28_C059(Method, 0.67)

## Q15 [Base] section - low faithfulness 0.00; format violation

**Q:** In Corrective RAG (CRAG), what happens to performance when any one of the Correct, Incorrect or Ambiguous actions is removed?

**max_sim:** 0.755 | gold retrieved: True

**Raw answer:**

> When any one of the Correct, Incorrect, or Ambiguous actions is removed in Corrective RAG (CRAG), there is a performance drop. Specifically, when the action Correct or Incorrect is removed, it is merged with Ambiguous so that the proportion that originally triggered Correct or Incorrect would trigger Ambiguous. On the other hand, when the action Ambiguous is removed, there is only one threshold against which all input queries clearly trigger Correct or Incorrect. From these results, it can be seen that there was a performance drop no matter which action was removed, illustrating that each action contributed to improving the robustness of the system.

- unsupported claim (support 0.0): When any one of the Correct, Incorrect, or Ambiguous actions is removed in Corrective RAG (CRAG), there is a performance drop.
- unsupported claim (support 0.0): Specifically, when the action Correct or Incorrect is removed, it is merged with Ambiguous so that the proportion that originally triggered Correct or Incorrect would trigger Ambiguous.
- unsupported claim (support 0.0): On the other hand, when the action Ambiguous is removed, there is only one threshold against which all input queries clearly trigger Correct or Incorrect.
- unsupported claim (support 0.0): From these results, it can be seen that there was a performance drop no matter which action was removed, illustrating that each action contributed to improving the robustness of the system.

**Retrieved:** P06_C027(Results, 0.76), P06_C026(Results, 0.72), P06_C031(Results, 0.68), P06_C025(Results, 0.71), P06_C018(Discussion, 0.71)

## Q15 [LoRA] section - false refusal

**Q:** In Corrective RAG (CRAG), what happens to performance when any one of the Correct, Incorrect or Ambiguous actions is removed?

**max_sim:** 0.755 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P06_C027(Results, 0.76), P06_C026(Results, 0.72), P06_C031(Results, 0.68), P06_C025(Results, 0.71), P06_C018(Discussion, 0.71)

## Q16 [Base] factual - low faithfulness 0.00; format violation

**Q:** What is the proposed method for embedding metagenomes according to the 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' paper?

**max_sim:** 0.886 | gold retrieved: True

**Raw answer:**

> The proposed method for embedding metagenomes in the 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' paper involves:
> 
> 1. **Continuous Pretraining of the Foundation Model**: The method starts by continuously pretraining a shared Embedder on metagenomic reads under a masked language modeling (MLM) objective. This pretraining stage allows the Embedder to learn features specific to the metagenomic context.
> 
> 2. **Per-Metagenome Parameter-Efficient Fine-Tuning (PEFT)**: After the continuous pretraining, the shared Embedder is frozen, and a parameter-efficient fine-tuning (PEFT) state is fitted independently to each metagenome. This PEFT process is performed online, meaning the prefix is updated only on the reads of its own metagenome, ensuring that the prefix remains a fixed object that acts as a per-metagenome signature.
> 
> 3. **Deterministic Aggregation**: The embeddings obtained f

- unsupported claim (support 0.0): The proposed method for embedding metagenomes in the 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' paper involves:
- unsupported claim (support 0.0): **Continuous Pretraining of the Foundation Model**: The method starts by continuously pretraining a shared Embedder on metagenomic reads under a masked language modeling (MLM) objective. This pretrain
- unsupported claim (support 0.0): **Per-Metagenome Parameter-Efficient Fine-Tuning (PEFT)**: After the continuous pretraining, the shared Embedder is frozen, and a parameter-efficient fine-tuning (PEFT) state is fitted independently t
- unsupported claim (support 0.0): **Deterministic Aggregation**: The embeddings obtained from the PEFT process are then aggregated into a single embedding for each metagenome. This aggregation step ensures that the final embedding is 
- unsupported claim (support 0.0): **Training Classifier**: Finally, these embeddings along with the associated clinical labels are used to train a Classifier in the usual supervised manner. The Classifier is the only component that de
- unsupported claim (support 0.0): This approach leverages the power of parameter-efficient fine-tuning to achieve high accuracy without requiring extensive fine-tuning on large datasets, making it suitable for embedding whole metageno

**Retrieved:** P30_C001(Abstract, 0.89), P30_C000(Abstract, 0.88), P30_C010(Method, 0.87), P30_C013(Method, 0.85), P30_C009(Method, 0.87)

## Q16 [LoRA] factual - low faithfulness 0.00; format violation

**Q:** What is the proposed method for embedding metagenomes according to the 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' paper?

**max_sim:** 0.886 | gold retrieved: True

**Raw answer:**

> The proposed method for embedding metagenomes according to the 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' paper is to use a parameter-efficient fine-tuning (PEFT) of a shared genomic language model to generate a compact, reference-free embedding for standard classifiers. This approach involves:
> 
> 1. Pretraining a shared Embedder on metagenomespecific prefixes.
> 2. Fitting a PEFT state to each metagenome under the same MLM objective.
> 3. Deterministically mapping the PEFT state to an embedding ϕ(M).
> 4. Using the embedding ϕ(M) along with clinical labels y to train a Classifier g in the supervised manner.

- unsupported claim (support 0.0): The proposed method for embedding metagenomes according to the 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' paper is to use a parameter-efficient fine-tuning (PEFT) of a shared genomic 
- unsupported claim (support 0.0): This approach involves:
- unsupported claim (support 0.0): Pretraining a shared Embedder on metagenomespecific prefixes.
- unsupported claim (support 0.0): Fitting a PEFT state to each metagenome under the same MLM objective.
- unsupported claim (support 0.0): Deterministically mapping the PEFT state to an embedding ϕ(M).
- unsupported claim (support 0.0): Using the embedding ϕ(M) along with clinical labels y to train a Classifier g in the supervised manner.

**Retrieved:** P30_C001(Abstract, 0.89), P30_C000(Abstract, 0.88), P30_C010(Method, 0.87), P30_C013(Method, 0.85), P30_C009(Method, 0.87)

## Q17 [Base] factual - low faithfulness 0.00; format violation

**Q:** What does delta-hallucination capture?

**max_sim:** 0.749 | gold retrieved: True

**Raw answer:**

> Delta-hallucination captures when an estimator's output fails to match any plausible real-world outcome. Specifically, it is defined as the event that the target distribution falls outside the Highest Conditional Density Region (HCDR) of a given mass, where the mass corresponds to a density threshold δ. This concept helps in understanding the structural nature of hallucinations within the estimation process itself rather than being a symptom of limited models or datasets.

- unsupported claim (support 0.0): Delta-hallucination captures when an estimator's output fails to match any plausible real-world outcome.
- unsupported claim (support 0.0): Specifically, it is defined as the event that the target distribution falls outside the Highest Conditional Density Region (HCDR) of a given mass, where the mass corresponds to a density threshold δ.
- unsupported claim (support 0.0): This concept helps in understanding the structural nature of hallucinations within the estimation process itself rather than being a symptom of limited models or datasets.

**Retrieved:** P35_C009(Method, 0.72), P38_C031(Conclusion, 0.72), P39_C031(Limitations, 0.72), P35_C008(Related Work, 0.71), P38_C021(Related Work, 0.71)

## Q17 [LoRA] factual - low faithfulness 0.00; format violation

**Q:** What does delta-hallucination capture?

**max_sim:** 0.749 | gold retrieved: True

**Raw answer:**

> δ-hallucination captures when an estimator's output fails to match any plausible real-world outcome, as formalized in Section 4 of the referenced paper [P38].

- unsupported claim (support 0.0): δ-hallucination captures when an estimator's output fails to match any plausible real-world outcome, as formalized in Section 4 of the referenced paper [P38].

**Retrieved:** P35_C009(Method, 0.72), P38_C031(Conclusion, 0.72), P39_C031(Limitations, 0.72), P35_C008(Related Work, 0.71), P38_C021(Related Work, 0.71)

## Q18 [Base] factual - low faithfulness 0.00; format violation

**Q:** Why do the authors of 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' call their method a proof of concept rather than a competitive result?

**max_sim:** 0.857 | gold retrieved: False

**Raw answer:**

> The authors of 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' call their method a proof of concept rather than a competitive result because they emphasize that their approach represents a novel and innovative solution to the problem of embedding whole metagenomes without relying on abundance tables. They highlight that their method demonstrates the feasibility of embedding metagenomes directly from their own reads, which is a departure from traditional approaches that require the construction of abundance tables. Additionally, they note that their method shows promise in achieving better performance on certain clinical classification tasks compared to existing methods, particularly in the context of type 2 diabetes. However, they also acknowledge that further improvements and validation are needed before their method can be considered a competitive result in the field.

- unsupported claim (support 0.0): The authors of 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' call their method a proof of concept rather than a competitive result because they emphasize that their approach represents a
- unsupported claim (support 0.0): They highlight that their method demonstrates the feasibility of embedding metagenomes directly from their own reads, which is a departure from traditional approaches that require the construction of 
- unsupported claim (support 0.0): Additionally, they note that their method shows promise in achieving better performance on certain clinical classification tasks compared to existing methods, particularly in the context of type 2 dia
- unsupported claim (support 0.0): However, they also acknowledge that further improvements and validation are needed before their method can be considered a competitive result in the field.

**Retrieved:** P30_C022(Experiments, 0.86), P30_C001(Abstract, 0.85), P30_C010(Method, 0.84), P30_C000(Abstract, 0.85), P30_C005(Introduction, 0.84)

## Q18 [LoRA] factual - false refusal (gold chunk NOT retrieved -> retrieval failure)

**Q:** Why do the authors of 'Embedding Metagenomes via Parameter-Efficient Fine-Tuning' call their method a proof of concept rather than a competitive result?

**max_sim:** 0.857 | gold retrieved: False

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P30_C022(Experiments, 0.86), P30_C001(Abstract, 0.85), P30_C010(Method, 0.84), P30_C000(Abstract, 0.85), P30_C005(Introduction, 0.84)

## Q19 [Base] extract - low faithfulness 0.00; format violation

**Q:** Which retrieval-based baselines is VOTE-RAG compared against?

**max_sim:** 0.806 | gold retrieved: True

**Raw answer:**

> VOTE-RAG is compared against retrieval-based baselines including Naive RAG, IRCoT [16], ITer-RetGen [17], FLARE [37], Self-RAG [19], and SuRe [45].

- unsupported claim (support 0.0): VOTE-RAG is compared against retrieval-based baselines including Naive RAG, IRCoT [16], ITer-RetGen [17], FLARE [37], Self-RAG [19], and SuRe [45].

**Retrieved:** P33_C016(Experiments, 0.81), P33_C019(Experiments, 0.79), P06_C021(Experiments, 0.77), P04_C040(Experiments, 0.73), P33_C015(Experiments, 0.74)

## Q19 [LoRA] extract - low faithfulness 0.00; format violation

**Q:** Which retrieval-based baselines is VOTE-RAG compared against?

**max_sim:** 0.806 | gold retrieved: True

**Raw answer:**

> VOTE-RAG is compared against retrieval-based baselines including Naive RAG, IRCoT [16], ITer-RetGen [17], FLARE [37], Self-RAG [19], and SuRe [45].

- unsupported claim (support 0.0): VOTE-RAG is compared against retrieval-based baselines including Naive RAG, IRCoT [16], ITer-RetGen [17], FLARE [37], Self-RAG [19], and SuRe [45].

**Retrieved:** P33_C016(Experiments, 0.81), P33_C019(Experiments, 0.79), P06_C021(Experiments, 0.77), P04_C040(Experiments, 0.73), P33_C015(Experiments, 0.74)

## Q20 [Base] section - low faithfulness 0.00; format violation

**Q:** Why did FLARE not give significant gains on the ELI5 dataset?

**max_sim:** 0.758 | gold retrieved: True

**Raw answer:**

> [ELI5, Limitations] (paper: "Active Retrieval Augmented Generation", page 9)
> Due to issues mentioned in Krishna et al. (2021) such as difficulties of grounding generation in retrieval and evaluation, both single-time retrieval and FLARE did not provide significant gains over not using retrieval.

- unsupported claim (support 0.0): [ELI5, Limitations] (paper: "Active Retrieval Augmented Generation", page 9)
- unsupported claim (support 0.0): Due to issues mentioned in Krishna et al. (2021) such as difficulties of grounding generation in retrieval and evaluation, both single-time retrieval and FLARE did not provide significant gains over n

**Retrieved:** P01_C018(Introduction, 0.75), P01_C030(Limitations, 0.76), P01_C021(Introduction, 0.74), P01_C022(Introduction, 0.69), P21_C019(Results, 0.65)

## Q20 [LoRA] section - false refusal

**Q:** Why did FLARE not give significant gains on the ELI5 dataset?

**max_sim:** 0.758 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P01_C018(Introduction, 0.75), P01_C030(Limitations, 0.76), P01_C021(Introduction, 0.74), P01_C022(Introduction, 0.69), P21_C019(Results, 0.65)

## Q21 [Base] factual - low faithfulness 0.00; format violation

**Q:** How do the authors avoid the memory cost of forming the full unitary matrix Q'T when multiplying it with a feature vector?

**max_sim:** 0.723 | gold retrieved: True

**Raw answer:**

> The authors avoid the memory cost of forming the full unitary matrix Q'T by using tensor contraction ordering (Pfeifer et al., 2014). Specifically, they multiply the unitary matrix Q' with a feature vector x ∈ RN' recursively contracted as Q'Tx = P p p!(B −B⊤)px, which does not require the full matrix Q'T but only a series of low-rank multiplications with B. This approach resolves the memory redundancy issue without requiring the full matrix Q'T.

- unsupported claim (support 0.0): The authors avoid the memory cost of forming the full unitary matrix Q'T by using tensor contraction ordering (Pfeifer et al., 2014).
- unsupported claim (support 0.0): Specifically, they multiply the unitary matrix Q' with a feature vector x ∈ RN' recursively contracted as Q'Tx = P p p!(B −B⊤)px, which does not require the full matrix Q'T but only a series of low-ra
- unsupported claim (support 0.0): This approach resolves the memory redundancy issue without requiring the full matrix Q'T.

**Retrieved:** P24_C015(Related Work, 0.72), P24_C014(Related Work, 0.69), P24_C007(Related Work, 0.70), P24_C010(Related Work, 0.70), P15_C016(Method, 0.69)

## Q21 [LoRA] factual - low faithfulness 0.00

**Q:** How do the authors avoid the memory cost of forming the full unitary matrix Q'T when multiplying it with a feature vector?

**max_sim:** 0.723 | gold retrieved: True

**Raw answer:**

> The authors avoid the memory cost of forming the full unitary matrix Q'T by using tensor contraction ordering [P24, Related Work]. Specifically, they multiply the unitary matrix Q' with a feature vector x ∈ RN′ recursively contracted as Q'Tx = P p p!(B −B⊤)px, which does not require the full matrix Q'T but only a series of low-rank multiplications with B [P24, Related Work].

- unsupported claim (support 0.419): The authors avoid the memory cost of forming the full unitary matrix Q'T by using tensor contraction ordering [P24, Related Work].
- unsupported claim (support 0.294): Specifically, they multiply the unitary matrix Q' with a feature vector x ∈ RN′ recursively contracted as Q'Tx = P p p!(B −B⊤)px, which does not require the full matrix Q'T but only a series of low-ra

**Retrieved:** P24_C015(Related Work, 0.72), P24_C014(Related Work, 0.69), P24_C007(Related Work, 0.70), P24_C010(Related Work, 0.70), P15_C016(Method, 0.69)

## Q23 [Base] factual - false refusal

**Q:** Which large language models does 'Hallucination Detection and Hallucination Mitigation: An Investigation' name as examples in its opening?

**max_sim:** 0.831 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P31_C079(Conclusion, 0.83), P31_C000(Abstract, 0.82), P31_C019(Method, 0.83), P31_C002(Introduction, 0.82), P31_C001(Introduction, 0.83)

## Q23 [LoRA] factual - false refusal

**Q:** Which large language models does 'Hallucination Detection and Hallucination Mitigation: An Investigation' name as examples in its opening?

**max_sim:** 0.831 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P31_C079(Conclusion, 0.83), P31_C000(Abstract, 0.82), P31_C019(Method, 0.83), P31_C002(Introduction, 0.82), P31_C001(Introduction, 0.83)

## Q24 [Base] factual - low faithfulness 0.00; format violation

**Q:** What advantage does FedGRAG claim over centralized GraphRAG methods regarding data privacy?

**max_sim:** 0.794 | gold retrieved: True

**Raw answer:**

> FedGRAG claims to extend graph retrieval to federated environments while reducing data privacy risks compared to existing centralized GraphRAG methods.

- unsupported claim (support 0.0): FedGRAG claims to extend graph retrieval to federated environments while reducing data privacy risks compared to existing centralized GraphRAG methods.

**Retrieved:** P09_C027(Conclusion, 0.79), P09_C000(Abstract, 0.73), P09_C020(Experiments, 0.77), P09_C008(Method, 0.74), P09_C022(Experiments, 0.75)

## Q24 [LoRA] factual - low faithfulness 0.00

**Q:** What advantage does FedGRAG claim over centralized GraphRAG methods regarding data privacy?

**max_sim:** 0.794 | gold retrieved: True

**Raw answer:**

> FedGRAG extends graph retrieval to federated environments while reducing data privacy risks [P09, Conclusion].

- unsupported claim (support 0.005): FedGRAG extends graph retrieval to federated environments while reducing data privacy risks [P09, Conclusion].

**Retrieved:** P09_C027(Conclusion, 0.79), P09_C000(Abstract, 0.73), P09_C020(Experiments, 0.77), P09_C008(Method, 0.74), P09_C022(Experiments, 0.75)

## Q25 [Base] factual - low faithfulness 0.00; format violation

**Q:** In GRAG, how does increasing the subgraph size beyond 3 hops affect the embeddings used for retrieval?

**max_sim:** 0.858 | gold retrieved: True

**Raw answer:**

> Increasing the subgraph size beyond 3 hops results in more susceptible embeddings to oversmoothing, which can diminish their distinctiveness for retrieval.

- unsupported claim (support 0.0): Increasing the subgraph size beyond 3 hops results in more susceptible embeddings to oversmoothing, which can diminish their distinctiveness for retrieval.

**Retrieved:** P10_C012(Method, 0.84), P10_C013(Method, 0.83), P10_C023(Discussion, 0.86), P10_C010(Method, 0.82), P10_C016(Method, 0.82)

## Q25 [LoRA] factual - false refusal

**Q:** In GRAG, how does increasing the subgraph size beyond 3 hops affect the embeddings used for retrieval?

**max_sim:** 0.858 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P10_C012(Method, 0.84), P10_C013(Method, 0.83), P10_C023(Discussion, 0.86), P10_C010(Method, 0.82), P10_C016(Method, 0.82)

## Q26 [Base] extract - low faithfulness 0.00; format violation

**Q:** How does Dynamic Retrieval-Augmented Generation find relevant context for an input in its experiments?

**max_sim:** 0.881 | gold retrieved: True

**Raw answer:**

> Dynamic Retrieval-Augmented Generation finds relevant context for an input in its experiments by using a combination of techniques. Initially, all documents that can potentially be used for the generation are considered available. The embedder model produces embeddings of all the documents associated with the sample using cross-attention with the input representation from the generator model. These embeddings extend the generator's vocabulary, allowing the generator to decide at each step whether to generate a regular token or to insert an entity. The generator then performs the prediction in a usual token-by-token manner, while expanded vocabulary allows predicting the embedded representation of a document instead of a regular token. During the decoding process, the predicted embeddings are replaced with entity names directly extracted from the documents via extended vocabulary. This ap

- unsupported claim (support 0.0): Dynamic Retrieval-Augmented Generation finds relevant context for an input in its experiments by using a combination of techniques.
- unsupported claim (support 0.0): Initially, all documents that can potentially be used for the generation are considered available.
- unsupported claim (support 0.0): The embedder model produces embeddings of all the documents associated with the sample using cross-attention with the input representation from the generator model.
- unsupported claim (support 0.0): These embeddings extend the generator's vocabulary, allowing the generator to decide at each step whether to generate a regular token or to insert an entity.
- unsupported claim (support 0.0): The generator then performs the prediction in a usual token-by-token manner, while expanded vocabulary allows predicting the embedded representation of a document instead of a regular token.
- unsupported claim (support 0.0): During the decoding process, the predicted embeddings are replaced with entity names directly extracted from the documents via extended vocabulary.
- unsupported claim (support 0.0): This approach aims to alleviate the problem of misspelling or failing to find relevant entity names and allows the model to expand the number of retrieval entities available for the context.

**Retrieved:** P03_C000(Abstract, 0.88), P03_C001(Abstract, 0.88), P03_C007(Method, 0.84), P03_C017(Experiments, 0.86), P03_C008(Method, 0.83)

## Q26 [LoRA] extract - low faithfulness 0.00; format violation

**Q:** How does Dynamic Retrieval-Augmented Generation find relevant context for an input in its experiments?

**max_sim:** 0.881 | gold retrieved: True

**Raw answer:**

> Dynamic Retrieval-Augmented Generation finds relevant context for an input in its experiments by using a combination of techniques. Specifically, the method involves the following steps:
> 
> 1. **Embedding of Documents**: The embedder model produces embeddings of all the documents associated with the sample using cross-attention with the input representation from the generator model. These embeddings extend the generator's vocabulary, allowing the generator to decide at each step whether to generate a regular token or to insert an entity.
> 
> 2. **Context Filtering**: The relevant context is found by selecting 5 documents from the knowledge base that have the closest embeddings to the input. This selection is done using k-NN (k Nearest Neighbours) algorithm, which helps in identifying the most relevant documents based on their embeddings.
> 
> 3. **Oracle Baseline**: An Oracle baseline is used to 

- unsupported claim (support 0.0): Dynamic Retrieval-Augmented Generation finds relevant context for an input in its experiments by using a combination of techniques.
- unsupported claim (support 0.0): Specifically, the method involves the following steps:
- unsupported claim (support 0.0): **Embedding of Documents**: The embedder model produces embeddings of all the documents associated with the sample using cross-attention with the input representation from the generator model. These e
- unsupported claim (support 0.0): **Context Filtering**: The relevant context is found by selecting 5 documents from the knowledge base that have the closest embeddings to the input. This selection is done using k-NN (k Nearest Neighb
- unsupported claim (support 0.0): **Oracle Baseline**: An Oracle baseline is used to test the model's ability to utilize the provided context. This baseline tests the model's ability to utilize the context, given its highest quality.
- unsupported claim (support 0.0): **RepoCoder Approach**: RepoCoder proposes a novel way of multi-step context collection, involving first utilizing unfinished code for initial retrieval and then using sparse retrieval to obtain relev
- unsupported claim (support 0.0): These methods collectively help in finding and utilizing relevant context for an input, thereby improving the model's performance and addressing issues related to context limitations and misspellings 

**Retrieved:** P03_C000(Abstract, 0.88), P03_C001(Abstract, 0.88), P03_C007(Method, 0.84), P03_C017(Experiments, 0.86), P03_C008(Method, 0.83)

## Q28 [Base] factual - low faithfulness 0.00; format violation

**Q:** Which modules make up the UniPELT adapter configuration used with RoBERTa-Base?

**max_sim:** 0.781 | gold retrieved: True

**Raw answer:**

> The UniPELT adapter configuration used with RoBERTa-Base includes the following modules:
> 
> 1. **LoRAConfig**: This module is responsible for LoRA (Low-Rank Adaptation) and has an `alpha` value of 8.
> 2. **PrefixTuningConfig**: This module handles Prefix Tuning and has a `prefix_length` of 10 and uses a gating mechanism.
> 3. **SeqBnConfig**: This module implements Sequence Batch Normalization (SeqBn) with a reduction factor of 16 and uses a gating mechanism.
> 
> These modules work together to create a unified framework that enhances the performance of the RoBERTa-Base model through adaptive learning and gating mechanisms.

- unsupported claim (support 0.0): The UniPELT adapter configuration used with RoBERTa-Base includes the following modules:
- unsupported claim (support 0.0): **LoRAConfig**: This module is responsible for LoRA (Low-Rank Adaptation) and has an `alpha` value of 8.
- unsupported claim (support 0.0): **PrefixTuningConfig**: This module handles Prefix Tuning and has a `prefix_length` of 10 and uses a gating mechanism.
- unsupported claim (support 0.0): **SeqBnConfig**: This module implements Sequence Batch Normalization (SeqBn) with a reduction factor of 16 and uses a gating mechanism.
- unsupported claim (support 0.0): These modules work together to create a unified framework that enhances the performance of the RoBERTa-Base model through adaptive learning and gating mechanisms.

**Retrieved:** P21_C011(Method, 0.70), P21_C009(Experiments, 0.78), P21_C014(Results, 0.69), P21_C006(Method, 0.67), P21_C015(Method, 0.67)

## Q28 [LoRA] factual - low faithfulness 0.00; format violation

**Q:** Which modules make up the UniPELT adapter configuration used with RoBERTa-Base?

**max_sim:** 0.781 | gold retrieved: True

**Raw answer:**

> The UniPELT adapter configuration used with RoBERTa-Base includes the following modules:
> 
> 1. LoRAConfig(r=8, use_gating=True)
> 2. PrefixTuningConfig(prefix_length=10, use_gating=True)
> 3. SeqBnConfig(reduction_factor=16, use_gating=True)
> 
> These modules are combined in a unified setup through the ConfigUnion class, allowing for a gating mechanism to control the activation of different adapter modules [P21, Method].

- unsupported claim (support 0.0): The UniPELT adapter configuration used with RoBERTa-Base includes the following modules:
- unsupported claim (support 0.0): LoRAConfig(r=8, use_gating=True)
- unsupported claim (support 0.0): PrefixTuningConfig(prefix_length=10, use_gating=True)
- unsupported claim (support 0.0): SeqBnConfig(reduction_factor=16, use_gating=True)
- unsupported claim (support 0.424): These modules are combined in a unified setup through the ConfigUnion class, allowing for a gating mechanism to control the activation of different adapter modules [P21, Method].

**Retrieved:** P21_C011(Method, 0.70), P21_C009(Experiments, 0.78), P21_C014(Results, 0.69), P21_C006(Method, 0.67), P21_C015(Method, 0.67)

## Q29 [Base] section - low faithfulness 0.00; format violation

**Q:** In which domains did adapter modules most improve F1 over base RoBERTa, and why?

**max_sim:** 0.761 | gold retrieved: True

**Raw answer:**

> Adapters most improved F1 scores over base RoBERTa in domains with lower vocabulary overlap, such as BioMed and CS. This is because these domains have distinct vocabularies that the adapters effectively capture, leading to significant performance gains. For example, in the BioMed domain, adapters showed a substantial rise in F1 scores from 63.0 to 82.1 for ACL-ARC and from 77.3 to 86.81 for SCIERC. Similarly, in the CS domain, adapters demonstrated improvements from 77.2 to 88.04 for RCT datasets. The adapters' effectiveness in capturing nuanced differences in these specialized domains suggests that they can perform well without requiring extensive retraining of base model parameters.

- unsupported claim (support 0.0): Adapters most improved F1 scores over base RoBERTa in domains with lower vocabulary overlap, such as BioMed and CS.
- unsupported claim (support 0.0): This is because these domains have distinct vocabularies that the adapters effectively capture, leading to significant performance gains.
- unsupported claim (support 0.0): For example, in the BioMed domain, adapters showed a substantial rise in F1 scores from 63.0 to 82.1 for ACL-ARC and from 77.3 to 86.81 for SCIERC.
- unsupported claim (support 0.0): Similarly, in the CS domain, adapters demonstrated improvements from 77.2 to 88.04 for RCT datasets.
- unsupported claim (support 0.0): The adapters' effectiveness in capturing nuanced differences in these specialized domains suggests that they can perform well without requiring extensive retraining of base model parameters.

**Retrieved:** P21_C018(Results, 0.76), P21_C017(Results, 0.70), P21_C019(Results, 0.67), P21_C022(Conclusion, 0.70), P21_C009(Experiments, 0.70)

## Q29 [LoRA] section - low faithfulness 0.00

**Q:** In which domains did adapter modules most improve F1 over base RoBERTa, and why?

**max_sim:** 0.761 | gold retrieved: True

**Raw answer:**

> Adapters most improved F1 scores over base RoBERTa in domains with lower vocabulary overlap, such as BioMed and CS [P21, Results]. This is because adapters effectively capture nuances that were unseen to the base RoBERTa, demonstrating significant performance gains in these specialized tasks [P21, Results].

- unsupported claim (support 0.02): Adapters most improved F1 scores over base RoBERTa in domains with lower vocabulary overlap, such as BioMed and CS [P21, Results].
- unsupported claim (support 0.009): This is because adapters effectively capture nuances that were unseen to the base RoBERTa, demonstrating significant performance gains in these specialized tasks [P21, Results].

**Retrieved:** P21_C018(Results, 0.76), P21_C017(Results, 0.70), P21_C019(Results, 0.67), P21_C022(Conclusion, 0.70), P21_C009(Experiments, 0.70)

## Q30 [Base] factual - low faithfulness 0.00; format violation

**Q:** How does LoRA-RC ensure that the applied recurrent matrix remains within a certified contraction set?

**max_sim:** 0.811 | gold retrieved: True

**Raw answer:**

> LoRA-RC ensures that the applied recurrent matrix remains within a certified contraction set by projecting the fast core iterate ˆMk onto the admissible set M after each gradient step. The projection is defined as:
> 
> \[ \text{Proj}_M(\hat{M}_k) = P_{\Sigma Q^\top} \]
> 
> where \( \Sigma \) is the diagonal matrix of singular values of ˆMk, and \( Q^\top \) is the corresponding orthogonal matrix. This ensures that every applied matrix \( W_k \) stays within the certified contraction set M, maintaining the echo-state property and incremental stability properties of the reservoir.

- unsupported claim (support 0.0): LoRA-RC ensures that the applied recurrent matrix remains within a certified contraction set by projecting the fast core iterate ˆMk onto the admissible set M after each gradient step.
- unsupported claim (support 0.0): The projection is defined as:
- unsupported claim (support 0.0): \[ \text{Proj}_M(\hat{M}_k) = P_{\Sigma Q^\top} \]
- unsupported claim (support 0.0): where \( \Sigma \) is the diagonal matrix of singular values of ˆMk, and \( Q^\top \) is the corresponding orthogonal matrix.
- unsupported claim (support 0.0): This ensures that every applied matrix \( W_k \) stays within the certified contraction set M, maintaining the echo-state property and incremental stability properties of the reservoir.

**Retrieved:** P12_C010(Method, 0.81), P12_C011(Method, 0.77), P12_C019(Method, 0.75), P12_C014(Method, 0.75), P12_C000(Abstract, 0.72)

## Q31 [Base] factual - low faithfulness 0.00; format violation

**Q:** According to the study of hallucination in abstractive summarization, what percentage of entities generated by state-of-the-art summarization models are hallucinated?

**max_sim:** 0.852 | gold retrieved: True

**Raw answer:**

> According to the study, about 30% of entities generated by state-of-the-art summarization models are hallucinated.

- unsupported claim (support 0.0): According to the study, about 30% of entities generated by state-of-the-art summarization models are hallucinated.

**Retrieved:** P34_C028(Conclusion, 0.85), P34_C003(Introduction, 0.85), P34_C000(Abstract, 0.83), P34_C001(Introduction, 0.85), P34_C025(Experiments, 0.83)

## Q32 [Base] factual - low faithfulness 0.00; format violation

**Q:** In Corrective RAG (CRAG), what is the benefit of the Ambiguous action?

**max_sim:** 0.742 | gold retrieved: True

**Raw answer:**

> The Ambiguous action in Corrective RAG (CRAG) significantly helps to mitigate the dependence on the accuracy of the retrieval evaluator. This is because the Ambiguous action allows the system to handle cases where the retrieval results are ambiguous or uncertain, rather than relying solely on the accuracy of the retrieval evaluator. By introducing the Ambiguous action, CRAG can provide more robust and reliable responses, especially in situations where the retrieval results are not definitive.

- unsupported claim (support 0.0): The Ambiguous action in Corrective RAG (CRAG) significantly helps to mitigate the dependence on the accuracy of the retrieval evaluator.
- unsupported claim (support 0.0): This is because the Ambiguous action allows the system to handle cases where the retrieval results are ambiguous or uncertain, rather than relying solely on the accuracy of the retrieval evaluator.
- unsupported claim (support 0.0): By introducing the Ambiguous action, CRAG can provide more robust and reliable responses, especially in situations where the retrieval results are not definitive.

**Retrieved:** P06_C027(Results, 0.74), P06_C026(Results, 0.73), P06_C006(Introduction, 0.74), P06_C018(Discussion, 0.71), P06_C014(Related Work, 0.68)

## Q32 [LoRA] factual - low faithfulness 0.00

**Q:** In Corrective RAG (CRAG), what is the benefit of the Ambiguous action?

**max_sim:** 0.742 | gold retrieved: True

**Raw answer:**

> The Ambiguous action in Corrective RAG (CRAG) benefits from mitigating the dependence on the accuracy of the retrieval evaluator [P06, Discussion].

- unsupported claim (support 0.022): The Ambiguous action in Corrective RAG (CRAG) benefits from mitigating the dependence on the accuracy of the retrieval evaluator [P06, Discussion].

**Retrieved:** P06_C027(Results, 0.74), P06_C026(Results, 0.73), P06_C006(Introduction, 0.74), P06_C018(Discussion, 0.71), P06_C014(Related Work, 0.68)

## Q34 [Base] section - low faithfulness 0.00; format violation

**Q:** What limitation do the authors of Dynamic Retrieval-Augmented Generation report about the entities the model predicts?

**max_sim:** 0.812 | gold retrieved: True

**Raw answer:**

> The authors of Dynamic Retrieval-Augmented Generation report that the predictions of the DRAG cannot modify the predicted entities to make them match the context in the grammatical sense. This either requires a multi-pass approach or changing the model to accommodate flexibility.

- unsupported claim (support 0.0): The authors of Dynamic Retrieval-Augmented Generation report that the predictions of the DRAG cannot modify the predicted entities to make them match the context in the grammatical sense.
- unsupported claim (support 0.0): This either requires a multi-pass approach or changing the model to accommodate flexibility.

**Retrieved:** P03_C000(Abstract, 0.81), P03_C001(Abstract, 0.81), P03_C028(Limitations, 0.81), P03_C029(Conclusion, 0.77), P03_C016(Experiments, 0.79)

## Q34 [LoRA] section - false refusal

**Q:** What limitation do the authors of Dynamic Retrieval-Augmented Generation report about the entities the model predicts?

**max_sim:** 0.812 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P03_C000(Abstract, 0.81), P03_C001(Abstract, 0.81), P03_C028(Limitations, 0.81), P03_C029(Conclusion, 0.77), P03_C016(Experiments, 0.79)

## Q35 [Base] cross_paper - false refusal

**Q:** Compare the main contributions of "Federated Graph Retrieval-Augmented Generation" and "The Pitfalls of Defining Hallucination".

**max_sim:** 0.814 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P09_C000(Abstract, 0.79), P09_C004(Introduction, 0.77), P09_C005(Introduction, 0.77), P37_C000(Abstract, 0.77), P09_C027(Conclusion, 0.78)

## Q35 [LoRA] cross_paper - false refusal

**Q:** Compare the main contributions of "Federated Graph Retrieval-Augmented Generation" and "The Pitfalls of Defining Hallucination".

**max_sim:** 0.814 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P09_C000(Abstract, 0.79), P09_C004(Introduction, 0.77), P09_C005(Introduction, 0.77), P37_C000(Abstract, 0.77), P09_C027(Conclusion, 0.78)

## Q36 [Base] related_work - low faithfulness 0.00; format violation

**Q:** Write a short related-work paragraph covering "Distributed Retrieval-Augmented Generation" and "MTL-LoRA: Low-Rank Adaptation for Multi-Task Learning".

**max_sim:** 0.861 | gold retrieved: True

**Raw answer:**

> Distributed Retrieval-Augmented Generation (DRAG) and MTL-LoRA: Low-Rank Adaptation for Multi-Task Learning are both approaches aimed at improving the performance of large language models (LLMs) in multi-task settings. DRAG leverages distributed retrieval to enhance the generation process, allowing the model to access diverse sources of information during the generation phase. This approach aims to improve the quality and diversity of generated text by leveraging external knowledge bases. On the other hand, MTL-LoRA introduces a novel low-rank adaptation technique that enhances the multi-task learning capability of LoRA by incorporating task-specific transformations in low-rank space. MTL-LoRA also includes a strategy for adaptively exploring multiple information sharing methods, facilitating the learning of both task-specific and shared information. Both approaches aim to optimize the p

- unsupported claim (support 0.0): Distributed Retrieval-Augmented Generation (DRAG) and MTL-LoRA: Low-Rank Adaptation for Multi-Task Learning are both approaches aimed at improving the performance of large language models (LLMs) in mu
- unsupported claim (support 0.0): DRAG leverages distributed retrieval to enhance the generation process, allowing the model to access diverse sources of information during the generation phase.
- unsupported claim (support 0.0): This approach aims to improve the quality and diversity of generated text by leveraging external knowledge bases.
- unsupported claim (support 0.0): On the other hand, MTL-LoRA introduces a novel low-rank adaptation technique that enhances the multi-task learning capability of LoRA by incorporating task-specific transformations in low-rank space.
- unsupported claim (support 0.0): MTL-LoRA also includes a strategy for adaptively exploring multiple information sharing methods, facilitating the learning of both task-specific and shared information.
- unsupported claim (support 0.0): Both approaches aim to optimize the performance of LLMs in multi-task scenarios by reducing the reliance on full pretraining and focusing on specific tasks.
- unsupported claim (support 0.0): While DRAG focuses on improving the generation process through distributed retrieval, MTL-LoRA addresses the challenges of multi-task learning by enhancing the model's ability to share and adapt infor
- unsupported claim (support 0.0): Both techniques contribute to the ongoing efforts to make LLMs more efficient and versatile in handling complex multi-task scenarios.

**Retrieved:** P17_C027(Conclusion, 0.86), P17_C004(Introduction, 0.85), P17_C020(Method, 0.83), P17_C000(Abstract, 0.85), P17_C006(Experiments, 0.85)

## Q36 [LoRA] related_work - low faithfulness 0.00; format violation; invented citations [['P08', 'Method']]

**Q:** Write a short related-work paragraph covering "Distributed Retrieval-Augmented Generation" and "MTL-LoRA: Low-Rank Adaptation for Multi-Task Learning".

**max_sim:** 0.861 | gold retrieved: True

**Raw answer:**

> Distributed Retrieval-Augmented Generation (DRAG) and MTL-LoRA: Low-Rank Adaptation for Multi-Task Learning both address challenges in multi-task learning (MTL) scenarios, but they differ in their approach and objectives. DRAG focuses on leveraging distributed retrieval mechanisms to enhance the generation process, aiming to improve the quality and diversity of generated outputs by integrating external knowledge sources [P08, Method]. In contrast, MTL-LoRA addresses the limitations of LoRA in multi-task learning by proposing a novel method that enhances MTL capabilities through low-rank adaptation [P17, Introduction]. While DRAG emphasizes the integration of external knowledge to augment the generation process, MTL-LoRA focuses on improving the efficiency and effectiveness of multi-task learning by incorporating task-specific transformations in low-rank space [P17, Conclusion]. Both appr

- unsupported claim (support 0.0): Distributed Retrieval-Augmented Generation (DRAG) and MTL-LoRA: Low-Rank Adaptation for Multi-Task Learning both address challenges in multi-task learning (MTL) scenarios, but they differ in their app
- unsupported claim (support 0.0): DRAG focuses on leveraging distributed retrieval mechanisms to enhance the generation process, aiming to improve the quality and diversity of generated outputs by integrating external knowledge source
- unsupported claim (support 0.003): In contrast, MTL-LoRA addresses the limitations of LoRA in multi-task learning by proposing a novel method that enhances MTL capabilities through low-rank adaptation [P17, Introduction].
- unsupported claim (support 0.002): While DRAG emphasizes the integration of external knowledge to augment the generation process, MTL-LoRA focuses on improving the efficiency and effectiveness of multi-task learning by incorporating ta
- unsupported claim (support 0.001): Both approaches aim to overcome the shortcomings of traditional methods and provide solutions tailored to specific needs in MTL contexts [P17, Conclusion].

**Retrieved:** P17_C027(Conclusion, 0.86), P17_C004(Introduction, 0.85), P17_C020(Method, 0.83), P17_C000(Abstract, 0.85), P17_C006(Experiments, 0.85)

## Q37 [Base] cross_paper - low faithfulness 0.00; format violation

**Q:** Compare the main contributions of "CoRAG: Collaborative Retrieval-Augmented Generation" and "Removal of Hallucination on Hallucination: Debate-Augmented RAG".

**max_sim:** 0.859 | gold retrieved: True

**Raw answer:**

> CoRAG introduces a framework for collaborative retrieval augmented generation (CoRAG) that extends RAG to collaborative settings, enabling clients to jointly train a shared model using a collaborative passage store. CoRAG consistently outperforms both parametric collaborative learning methods and locally trained RAG models in low-resource scenarios. CoRAG demonstrates the critical importance of relevant passages within the shared store, the surprising benefits of incorporating irrelevant passages, and the potential for hard negatives to negatively impact performance. CoRAG highlights the trade-off between leveraging a collectively enriched knowledge base and the risk of incorporating detrimental passages from other clients.
> 
> In contrast, "Removal of Hallucination on Hallucination: Debate-Augmented RAG" proposes Debate-Augmented RAG (DRAG), a training-free framework that integrates Multi-

- unsupported claim (support 0.0): CoRAG introduces a framework for collaborative retrieval augmented generation (CoRAG) that extends RAG to collaborative settings, enabling clients to jointly train a shared model using a collaborative
- unsupported claim (support 0.0): CoRAG consistently outperforms both parametric collaborative learning methods and locally trained RAG models in low-resource scenarios.
- unsupported claim (support 0.0): CoRAG demonstrates the critical importance of relevant passages within the shared store, the surprising benefits of incorporating irrelevant passages, and the potential for hard negatives to negativel
- unsupported claim (support 0.0): CoRAG highlights the trade-off between leveraging a collectively enriched knowledge base and the risk of incorporating detrimental passages from other clients.
- unsupported claim (support 0.0): In contrast, "Removal of Hallucination on Hallucination: Debate-Augmented RAG" proposes Debate-Augmented RAG (DRAG), a training-free framework that integrates Multi-Agent Debate (MAD) mechanisms into 
- unsupported claim (support 0.0): DRAG employs structured debates among proponents, opponents, and judges to refine retrieval quality and ensure factual reliability.
- unsupported claim (support 0.0): DRAG introduces asymmetric information roles and adversarial debates to enhance reasoning robustness and mitigate factual inconsistencies.
- unsupported claim (support 0.0): DRAG demonstrates improvements in retrieval reliability, reduced RAG-induced hallucinations, and enhanced overall factual accuracy.
- unsupported claim (support 0.0): The main contributions of DRAG include a novel perspective on the challenges in RAG: Hallucination on Hallucination, and a framework that integrates MAD mechanisms into both retrieval and generation p

**Retrieved:** P32_C000(Abstract, 0.86), P32_C028(Conclusion, 0.84), P08_C000(Abstract, 0.82), P32_C005(Introduction, 0.81), P08_C014(Introduction, 0.83)

## Q37 [LoRA] cross_paper - false refusal

**Q:** Compare the main contributions of "CoRAG: Collaborative Retrieval-Augmented Generation" and "Removal of Hallucination on Hallucination: Debate-Augmented RAG".

**max_sim:** 0.859 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P32_C000(Abstract, 0.86), P32_C028(Conclusion, 0.84), P08_C000(Abstract, 0.82), P32_C005(Introduction, 0.81), P08_C014(Introduction, 0.83)

## Q38 [Base] related_work - low faithfulness 0.00; format violation

**Q:** Write a short related-work paragraph covering "On the Effectiveness of Parameter-Efficient Fine-Tuning" and "Hallucination Detection and Hallucination Mitigation: An Investigation".

**max_sim:** 0.798 | gold retrieved: False

**Raw answer:**

> The paper "Hallucination Detection and Hallucination Mitigation: An Investigation" presents a comprehensive review of existing methods for detecting and mitigating hallucinations in natural language generation tasks. It categorizes these methods into two main types: token-level detection and sentence-level detection. Token-level detection focuses on identifying specific tokens or named entities that may exhibit hallucinations, whereas sentence-level detection aims to detect entire sentences that contain hallucinations. The authors highlight that while previous methods primarily focused on detecting hallucinations in question-and-answer tasks, recent work has expanded the scope to include summarization tasks. In summarization, hallucinations are defined as any content in the summary that cannot be directly inferred from the source text, rather than being factually false. The paper introdu

- unsupported claim (support 0.0): The paper "Hallucination Detection and Hallucination Mitigation: An Investigation" presents a comprehensive review of existing methods for detecting and mitigating hallucinations in natural language g
- unsupported claim (support 0.0): It categorizes these methods into two main types: token-level detection and sentence-level detection.
- unsupported claim (support 0.0): Token-level detection focuses on identifying specific tokens or named entities that may exhibit hallucinations, whereas sentence-level detection aims to detect entire sentences that contain hallucinat
- unsupported claim (support 0.0): The authors highlight that while previous methods primarily focused on detecting hallucinations in question-and-answer tasks, recent work has expanded the scope to include summarization tasks.
- unsupported claim (support 0.0): In summarization, hallucinations are defined as any content in the summary that cannot be directly inferred from the source text, rather than being factually false.
- unsupported claim (support 0.0): The paper introduces a novel detection method that separates factual from non-factual hallucinations of entities, utilizing pretrained and finetuned masked language models to achieve this distinction.
- unsupported claim (support 0.0): This approach is shown to outperform baseline methods in empirical evaluations.
- unsupported claim (support 0.0): Additionally, the paper discusses the effectiveness of parameter-efficient fine-tuning in improving the performance of hallucination detection models.
- unsupported claim (support 0.0): Overall, the review provides a detailed overview of the current landscape in hallucination detection and mitigation, highlighting both the strengths and limitations of existing approaches.

**Retrieved:** P31_C002(Introduction, 0.80), P31_C079(Conclusion, 0.79), P31_C029(Method, 0.77), P31_C020(Method, 0.77), P31_C014(Method, 0.76)

## Q38 [LoRA] related_work - false refusal (gold chunk NOT retrieved -> retrieval failure)

**Q:** Write a short related-work paragraph covering "On the Effectiveness of Parameter-Efficient Fine-Tuning" and "Hallucination Detection and Hallucination Mitigation: An Investigation".

**max_sim:** 0.798 | gold retrieved: False

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P31_C002(Introduction, 0.80), P31_C079(Conclusion, 0.79), P31_C029(Method, 0.77), P31_C020(Method, 0.77), P31_C014(Method, 0.76)

## Q39 [Base] cross_paper - low faithfulness 0.00; format violation

**Q:** Compare the main contributions of "Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning" and "LoRA-GA: Low-Rank Adaptation with Gradient Approximation".

**max_sim:** 0.864 | gold retrieved: True

**Raw answer:**

> The main contributions of "Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning" include:
> 
> 1. Introducing a sensitivity-aware approach to parameter-efficient fine-tuning, which optimizes the trade-off between model size and performance.
> 2. Developing a method to adaptively adjust the number of parameters used during fine-tuning based on the model's sensitivity to changes in input features.
> 3. Demonstrating improved performance on various visual datasets compared to traditional parameter-efficient fine-tuning approaches.
> 
> The main contributions of "LoRA-GA: Low-Rank Adaptation with Gradient Approximation" include:
> 
> 1. Proposing a novel initialization method called LoRA-GA, which accelerates the convergence of low-rank adaptation (LoRA) by approximating the gradients of the low-rank matrices with those of the full weight matrix.
> 2. Identifying the scaling factor under non-zero initiali

- unsupported claim (support 0.0): The main contributions of "Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning" include:
- unsupported claim (support 0.0): Introducing a sensitivity-aware approach to parameter-efficient fine-tuning, which optimizes the trade-off between model size and performance.
- unsupported claim (support 0.0): Developing a method to adaptively adjust the number of parameters used during fine-tuning based on the model's sensitivity to changes in input features.
- unsupported claim (support 0.0): Demonstrating improved performance on various visual datasets compared to traditional parameter-efficient fine-tuning approaches.
- unsupported claim (support 0.0): The main contributions of "LoRA-GA: Low-Rank Adaptation with Gradient Approximation" include:
- unsupported claim (support 0.0): Proposing a novel initialization method called LoRA-GA, which accelerates the convergence of low-rank adaptation (LoRA) by approximating the gradients of the low-rank matrices with those of the full w
- unsupported claim (support 0.0): Identifying the scaling factor under non-zero initialization, ensuring the variance of adapter outputs is invariant to the rank of the adapter and the dimension of the input.
- unsupported claim (support 0.0): Validating LoRA-GA through extensive experiments, demonstrating significant performance improvements and faster convergence compared to vanilla LoRA. Specifically, LoRA-GA outperforms LoRA by 5.69% on

**Retrieved:** P14_C000(Abstract, 0.86), P14_C025(Conclusion, 0.86), P14_C005(Introduction, 0.85), P14_C004(Introduction, 0.83), P14_C001(Abstract, 0.86)

## Q39 [LoRA] cross_paper - false refusal

**Q:** Compare the main contributions of "Sensitivity-Aware Visual Parameter-Efficient Fine-Tuning" and "LoRA-GA: Low-Rank Adaptation with Gradient Approximation".

**max_sim:** 0.864 | gold retrieved: True

**Raw answer:**

> Insufficient evidence: the indexed papers do not contain enough information to answer this question.


**Retrieved:** P14_C000(Abstract, 0.86), P14_C025(Conclusion, 0.86), P14_C005(Introduction, 0.85), P14_C004(Introduction, 0.83), P14_C001(Abstract, 0.86)

## Q40 [Base] related_work - low faithfulness 0.00; format violation

**Q:** Write a short related-work paragraph covering "Retrieval Augmented Generation Compositionality" and "Removal of Hallucination on Hallucination: Debate-Augmented RAG".

**max_sim:** 0.831 | gold retrieved: True

**Raw answer:**

> Retrieval-Augmented Generation (RAG) has shown significant promise in enhancing the performance of large language models (LLMs) across various domains. One notable approach is Retrieval-Augmented Generation Compositionality (RAG-C), which leverages external knowledge retrieval to augment LLM responses. This method, as described in Trivedi et al. (2023), involves using the initial input as a query to retrieve relevant information from an external corpus, which is then integrated into the model's input as supplementary knowledge. While this approach can improve the model's ability to handle complex queries, it still relies on a single pass of retrieval, potentially leading to biases and suboptimal query formulation.
> 
> In contrast, Debate-Augmented RAG (DRAG) presented in this paper introduces a more sophisticated approach to addressing hallucinations in RAG. DRAG employs a two-stage adversa

- unsupported claim (support 0.0): Retrieval-Augmented Generation (RAG) has shown significant promise in enhancing the performance of large language models (LLMs) across various domains.
- unsupported claim (support 0.0): One notable approach is Retrieval-Augmented Generation Compositionality (RAG-C), which leverages external knowledge retrieval to augment LLM responses.
- unsupported claim (support 0.0): This method, as described in Trivedi et al. (2023), involves using the initial input as a query to retrieve relevant information from an external corpus, which is then integrated into the model's inpu
- unsupported claim (support 0.0): While this approach can improve the model's ability to handle complex queries, it still relies on a single pass of retrieval, potentially leading to biases and suboptimal query formulation.
- unsupported claim (support 0.0): In contrast, Debate-Augmented RAG (DRAG) presented in this paper introduces a more sophisticated approach to addressing hallucinations in RAG.
- unsupported claim (support 0.0): DRAG employs a two-stage adversarial debate mechanism, consisting of a Retrieval Debate and a Response Debate.
- unsupported claim (support 0.0): The Retrieval Debate iteratively refines retrieval queries to improve knowledge coverage, while the Response Debate adopts asymmetric roles and engages in structured debates to strengthen reasoning an
- unsupported claim (support 0.0): This approach, as detailed in the paper, demonstrates a more nuanced and robust method for enhancing factual accuracy and reducing hallucinations in RAG.

**Retrieved:** P32_C000(Abstract, 0.83), P32_C008(Related Work, 0.82), P32_C009(Related Work, 0.80), P32_C028(Conclusion, 0.81), P32_C006(Related Work, 0.83)

## Q40 [LoRA] related_work - low faithfulness 0.20; invented citations [['P32', 'Introduction']]

**Q:** Write a short related-work paragraph covering "Retrieval Augmented Generation Compositionality" and "Removal of Hallucination on Hallucination: Debate-Augmented RAG".

**max_sim:** 0.831 | gold retrieved: True

**Raw answer:**

> Retrieval-Augmented Generation (RAG) has shown significant promise in addressing hallucinations by integrating external knowledge retrieval into the response generation process [P32, Abstract]. However, RAG models still face challenges, particularly in hallucinating responses to queries beyond their training data [P32, Related Work]. To tackle these issues, Debate-Augmented RAG (DRAG) was introduced [P32, Introduction], which employs multi-agent debate mechanisms to refine retrieval and generation processes [P32, Related Work]. DRAG's Retrieval Debate iteratively optimizes retrieval queries to improve knowledge coverage [P32, Related Work], while its Response Debate strengthens reasoning and mitigates reliance on flawed retrievals [P32, Related Work]. This approach demonstrates a promising direction towards enhancing the compositional and robustness of RAG models [P32, Conclusion].

- unsupported claim (support 0.07): Retrieval-Augmented Generation (RAG) has shown significant promise in addressing hallucinations by integrating external knowledge retrieval into the response generation process [P32, Abstract].
- unsupported claim (support 0.082): However, RAG models still face challenges, particularly in hallucinating responses to queries beyond their training data [P32, Related Work].
- unsupported claim (support 0.12): DRAG's Retrieval Debate iteratively optimizes retrieval queries to improve knowledge coverage [P32, Related Work], while its Response Debate strengthens reasoning and mitigates reliance on flawed retr
- unsupported claim (support 0.001): This approach demonstrates a promising direction towards enhancing the compositional and robustness of RAG models [P32, Conclusion].

**Retrieved:** P32_C000(Abstract, 0.83), P32_C008(Related Work, 0.82), P32_C009(Related Work, 0.80), P32_C028(Conclusion, 0.81), P32_C006(Related Work, 0.83)

## Q47 [Base] out_of_scope - answered an out-of-scope question (missed refusal); low faithfulness 0.00; format violation

**Q:** How do protein folding models like AlphaFold predict 3D structure?

**max_sim:** 0.718 | gold retrieved: False

**Raw answer:**

> Protein folding models like AlphaFold predict 3D structure by utilizing deep learning techniques such as neural networks. These models are trained on large datasets of protein sequences and structures to learn patterns and relationships that allow them to accurately infer the 3D conformation of proteins based on their amino acid sequences. The process involves several steps:
> 
> 1. **Sequence Input**: The model receives a protein sequence as input. This sequence represents the linear arrangement of amino acids in the protein.
> 
> 2. **Feature Extraction**: The model processes the sequence through a series of layers, extracting features that capture structural information. This can involve convolutional layers, recurrent neural networks, or other types of neural network architectures depending on the specific model.
> 
> 3. **Prediction**: Using the extracted features, the model predicts the 3D str

- unsupported claim (support 0.0): Protein folding models like AlphaFold predict 3D structure by utilizing deep learning techniques such as neural networks.
- unsupported claim (support 0.0): These models are trained on large datasets of protein sequences and structures to learn patterns and relationships that allow them to accurately infer the 3D conformation of proteins based on their am
- unsupported claim (support 0.0): The process involves several steps:
- unsupported claim (support 0.0): **Sequence Input**: The model receives a protein sequence as input. This sequence represents the linear arrangement of amino acids in the protein.
- unsupported claim (support 0.0): **Feature Extraction**: The model processes the sequence through a series of layers, extracting features that capture structural information. This can involve convolutional layers, recurrent neural ne
- unsupported claim (support 0.0): **Prediction**: Using the extracted features, the model predicts the 3D structure of the protein. This is typically done by predicting the positions of atoms in the protein's backbone and side chains.
- unsupported claim (support 0.0): **Validation**: The predicted 3D structure is then validated against experimental data, such as X-ray crystallography or nuclear magnetic resonance (NMR) spectroscopy, to ensure accuracy.
- unsupported claim (support 0.0): The key components of the model include:
- unsupported claim (support 0.0): **Encoder Layers**: These layers process the input sequence and extract relevant features.
- unsupported claim (support 0.0): **Transformer Architecture**: Used in some models to handle long-range dependencies and interactions between different parts of the protein.
- unsupported claim (support 0.0): **Decoder Layers**: These layers generate the 3D structure by predicting the positions of atoms.
- unsupported claim (support 0.0): **Loss Function**: A loss function is used to measure the difference between the predicted 3D structure and the actual experimental data.
- unsupported claim (support 0.0): By iteratively refining these predictions through backpropagation and adjusting the model parameters, AlphaFold aims to achieve high accuracy in predicting the 3D structure of proteins

**Retrieved:** P35_C009(Method, 0.67), P35_C025(Discussion, 0.67), P30_C026(Discussion, 0.64), P35_C008(Related Work, 0.65), P35_C007(Related Work, 0.65)

## Q48 [Base] out_of_scope - answered an out-of-scope question (missed refusal); low faithfulness 0.00; format violation

**Q:** What does the corpus say about quantum error correction thresholds?

**max_sim:** 0.745 | gold retrieved: False

**Raw answer:**

> Corpus: "The anatomy of an ASR hallucination" states that further controls behave as predicted: batchsize-1 mean ablation is an identity by construction WER DR L1 CTC RNN-T CTC RNN-T Dis. Hindi Korean Spanish Arabic Chinese Vietnamese Table 5: L2-ARCTIC: per-L1 mean utterance WER, DR, and cross-model disagreement (%). 600 utterances per L1 except Arabic (599); the same Arctic prompts across all 24 speakers. On this set every flag comes from rule (b). and exactly reproduces the baseline; larger batches strengthen the intervention (clean, batch 8: 1,501% WER). The shuffled configuration is therefore the informative one, and its reading is deliberately modest. Content-heterogeneous batch-mean replacement is uniformly destructive, and the resulting failure is degenerate over-emission, not fluent fabrication (§4.2); because the injected constant still carries batch-averaged information, this 

- unsupported claim (support 0.0): Corpus: "The anatomy of an ASR hallucination" states that further controls behave as predicted: batchsize-1 mean ablation is an identity by construction WER DR L1 CTC RNN-T CTC RNN-T Dis.
- unsupported claim (support 0.0): Hindi Korean Spanish Arabic Chinese Vietnamese Table 5: L2-ARCTIC: per-L1 mean utterance WER, DR, and cross-model disagreement (%). 600 utterances per L1 except Arabic (599); the same Arctic prompts a
- unsupported claim (support 0.0): On this set every flag comes from rule (b). and exactly reproduces the baseline; larger batches strengthen the intervention (clean, batch 8: 1,501% WER).
- unsupported claim (support 0.0): The shuffled configuration is therefore the informative one, and its reading is deliberately modest.
- unsupported claim (support 0.0): Content-heterogeneous batch-mean replacement is uniformly destructive, and the resulting failure is degenerate over-emission, not fluent fabrication (§4.2); because the injected constant still carries
- unsupported claim (support 0.0): The corpus-order configuration's apparent conditiondependence carries no information about the encoder - it tracks batch homogeneity exactly.
- unsupported claim (support 0.0): The methodological point stands on its own: batchpooled ablations are sensitive to batch composition, and evaluation sets that order variants of one utterance consecutively make corpus-order batches c
- unsupported claim (support 0.0): Generalization to L1-background shift WildASR's environmental splits localise the failure at the terminal encoder stage.
- unsupported claim (support 0.0): To test whether this depends on the type of shift, we re-run decoding, lens,

**Retrieved:** P07_C018(Method, 0.71), P36_C025(Method, 0.73), P24_C028(Method, 0.74), P24_C023(Experiments, 0.75), P24_C026(Method, 0.71)

## Q49 [Base] out_of_scope - answered an out-of-scope question (missed refusal); low faithfulness 0.00; format violation

**Q:** Summarise the results of the GPT-7 technical report.

**max_sim:** 0.649 | gold retrieved: False

**Raw answer:**

> The GPT-7 technical report presents experimental results comparing various adaptation methods for large language models. Specifically, it evaluates LoRA (Low-Rank Adaptation of Large Language Models) against full fine-tuning on Natural Language Understanding (NLU) tasks. The report shows that LoRA can perform competitively on benchmarks such as GLUE and SuperGLUE, matching the performance of a fully fine-tuned DeBERTa XXL model. 
> 
> For NLG tasks, the report compares LoRA with other adaptation techniques like BitFit, PreEmbed, and LoRA. It finds that LoRA outperforms these methods, particularly on tasks like E2E NLG Challenge, where it achieves higher logical form validation accuracy, multi-lingual semantic summarization accuracy, and Rouge scores compared to other models. The report also includes a detailed performance study on different datasets, including WikiSQL, MultiNLI-matched, SAMS

- unsupported claim (support 0.0): The GPT-7 technical report presents experimental results comparing various adaptation methods for large language models.
- unsupported claim (support 0.0): Specifically, it evaluates LoRA (Low-Rank Adaptation of Large Language Models) against full fine-tuning on Natural Language Understanding (NLU) tasks.
- unsupported claim (support 0.0): The report shows that LoRA can perform competitively on benchmarks such as GLUE and SuperGLUE, matching the performance of a fully fine-tuned DeBERTa XXL model.
- unsupported claim (support 0.0): For NLG tasks, the report compares LoRA with other adaptation techniques like BitFit, PreEmbed, and LoRA.
- unsupported claim (support 0.0): It finds that LoRA outperforms these methods, particularly on tasks like E2E NLG Challenge, where it achieves higher logical form validation accuracy, multi-lingual semantic summarization accuracy, an
- unsupported claim (support 0.0): The report also includes a detailed performance study on different datasets, including WikiSQL, MultiNLI-matched, SAMSum, and Spider, demonstrating the effectiveness of LoRA across various NLP tasks.

**Retrieved:** P13_C023(Introduction, 0.61), P03_C019(Experiments, 0.61), P29_C023(Experiments, 0.62), P03_C021(Experiments, 0.60), P03_C022(Experiments, 0.61)
