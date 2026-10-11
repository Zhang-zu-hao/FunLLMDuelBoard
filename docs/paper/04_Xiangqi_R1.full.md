# Xiangqi-R1: Enhancing Spatial Strategic Reasoning in LLMs for Chinese Chess via Reinforcement Learning

Source: https://arxiv.org/abs/2507.12215v2

Local PDF: [04_Xiangqi_R1.pdf](04_Xiangqi_R1.pdf)

This is automatically extracted PDF text, not an author-provided Markdown version. Reading order, equations, tables, ligatures, and figures may be imperfect. Use the original PDF for authoritative content and pagination.

## PDF Page 1

Xiangqi-R1: Enhancing Spatial Strategic Reasoning in LLMs
for Chinese Chess via Reinforcement Learning
Yuhao Chen, Shuochen Liu, Yuanjie Lyu, Chao Zhang, Jiayao Shi, Tong Xu*
University of Science and Technology of China
isyuhaochen@mail.ustc.edu.cn
tongxu@ustc.edu.cn
Abstract
Game playing has long served as a fundamen-
tal benchmark for evaluating Artificial General
Intelligence. While Large Language Models
(LLMs) have demonstrated impressive capabil-
ities in general reasoning, their effectiveness in
spatial strategic reasoning, which is critical for
complex and fully observable board games, re-
mains insufficiently explored. In this work, we
adopt Chinese Chess (Xiangqi) as a challeng-
ing and rich testbed due to its intricate rules and
spatial complexity. To advance LLMs’ strate-
gic competence in such environments, we pro-
pose a training framework tailored to Xiangqi,
built upon a large-scale dataset of five million
board-move pairs enhanced with expert annota-
tions and engine evaluations. Building on this
foundation, we introduceXiangqi-R1, a 7B-
parameter model trained in multi-stage manner.
Our Experimental results indicate that, despite
their size and power, general-purpose LLMs
struggle to achieve satisfactory performance
in these tasks. Compared to general-purpose
LLMs, Xiangqi-R1 greatly advances with an
18% rise in move legality and a 22% boost
in analysis accuracy. Our results point to a
promising path for creating general strategic
intelligence in complex areas. 1
1 Introduction
Game playing has long served as a key bench-
mark for evaluating intelligence, particularly in
the pursuit of Artificial General Intelligence (AGI).
In recent years, Large Language Models (LLMs)
have demonstrated remarkable general reasoning
capabilities, achieving performance comparable to
or even exceeding that of human experts across a
wide range of tasks (Guo et al., 2025; Yang et al.,
2025). However, their capabilities in fully observ-
able strategic game tasks involving spatial rule-
based reasoning and strategic decision-making re-
*Corresponding author.
1Code: https://github.com/isyuhaochen/Xiangqi-R1.
FEN: 3k2b2/1R1Cn4/4b2r1/p1p5p/9/2P3p2/P3PC1cP/8B/4K4/2Br1A3 w
Situation Analysis
Move Suggestion
b8b9
d8d3
b8b9  f3f8  b9d9 
1. Red has a rook and two cannons; 
Black has two rooks, one knight, one 
cannon, and an advanced pawn, givi
ng Black a material edge.
2. If Red doesn’t attack actively, defe
at will come quickly. Retreating the 
cannon is too passive. 
3. Despite being down a major piece, 
Red’s rook and cannon are pressurin
g Black’s king. After b8b9, Red thre
atens f3f8, seizing the initiative.
Conclusion: Clear advantage for Red.
a b c d e f g h i
0
1
2
3
4
5
6
7
8
9
Figure 1: The Spatial Strategic Reasoning capability
involves generating a coherent situation analysis and an
appropriate move suggestion, conditioned on a given
board state.
main inadequately validated. This gap constitutes
a critical challenge for LLMs’ progression towards
more generalized AI. Such tasks require models
to both understand complex rules and make strate-
gically sound, legal moves based on the current
board. We collectively refer to these comprehen-
sive abilities as Spatial Strategic Reasoning. This
term refers to the model’s ability to accurately in-
terpret the structure of a 2D board state, perform
effective analysis, and generate actions based solely
on text input, as illustrated in Fig. 1.
Efforts to overcome this challenge have focused
on exploring supervised fine-tuning (SFT) methods
for improving move generation in games. Notable
progress has been made in the domain of chess
with pioneering works such as ChessGPT (Feng
et al., 2023), ChessLLM (Zhang et al., 2025c), and
MATE (Wang et al., 2025). Despite this progress,
these studies still have two key limitations related
to spatial strategic reasoning. One limitation lies
at the modeling level, and the other lies at the eval-
uation level.First, prior work primarily focuses
on chess as the evaluation domain. While useful,
its regular geometry may allow models to gener-
ate legal moves without a deep understanding of
spatial constraints. We argue that Chinese Chess
arXiv:2507.12215v2  [cs.AI]  18 Nov 2025

## PDF Page 2

(Xiangqi) serves as a more challenging and infor-
mative testbed. Compared to chess, Xiangqi has a
larger board (9x10) and more types of pieces (7),
and it imposes stricter spatial constraints (e.g., Nine
Palaces). These factors require a deeper under-
standing of board structure and spatial reasoning.
Second, SFT improves recall and structural coher-
ence of generated outputs (Chu et al., 2025). How-
ever, SFT models trained on static game datasets
tend to memorize training patterns rather than de-
velop genuine strategic understanding, which leads
to struggles with novel board states and poor identi-
fication of optimal moves in unfamiliar situations.
To address these research gaps, we introduce a
comprehensive dataset for Xiangqi and propose a
reasoning model tailored for this domain, named
Xiangqi-R1. For dataset construction, we collected
professional game records from open-source Xi-
angqi platforms to build a large-scale dataset com-
prising five million board–move pairs. In addition,
we curated tens of thousands of high-quality anno-
tated samples, including move commentaries writ-
ten by human experts and advantage evaluations
as well as optimal move annotations generated by
the Pikafish engine (Pikafish Developers, 2025),
providing rich semantic and strategic information
to support advanced reasoning tasks.
To effectively utilize this data, especially the se-
mantically rich and complex commentary content
(as shown in Fig. 1), we propose a multi-stage train-
ing framework to enhance LLMs’ game reasoning
capabilities: (1) Fine-tuning based on large-scale
legal move data to enhance the model’s understand-
ing of spatial rules; (2) Integrating expert com-
mentary and engine-annotated data to improve the
model’s board state assessment and strategic expla-
nation capabilities; (3) Introducing a reinforcement
learning (RL) mechanism using a small amount
of data with multi-dimensional rewards (Move Re-
ward, Analysis Reward, and Format Reward) to
enhance the model’s reasoning stability in complex
games through policy optimization.
Experimental results validate the effectiveness
of our approach. Despite its modest scale of 7B
parameters, Xiangqi-R1 significantly outperforms
general-purpose models several times larger across
multiple key metrics in spatial strategic reason-
ing. For instance, compared to the strong model
Doubao-Pro-1.5-Think (Seed et al., 2025), the
move legality metric (legal@1) improved by18%,
and the board evaluation accuracy (3-class@1) im-
proved by22%, demonstrating that our method
significantly enhanced the model’s spatial strategic
reasoning capabilities in this scenario. In summary,
this research makes three key contributions:
1) We introduce the first Xiangqi-specific evalu-
ation framework that comprehensively assesses
LLMs’ spatial strategic reasoning across different
game stages and piece types, enabling fine-grained
performance analysis.
2) We propose a training strategy that integrates
expert knowledge, engine annotations, and a multi-
dimensional RL reward mechanism to enhance the
model’s spatial strategic reasoning capabilities.
3) Experimental results show that despite having
only 7B parameters, Xiangqi-R1 surpasses larger
general LLMs in Xiangqi spatial reasoning, exhibit-
ing superior reasoning and strategic adaptability.
2 Related Work
2.1 Artificial Intelligence in Chess-like Games
The development of AI has reshaped traditional
board games such as chess, turning them into
testbeds for strategic reasoning and platforms for
algorithmic innovation. From Deep Blue’s brute-
force search and handcrafted evaluation functions
to Stockfish’s α–β pruning and refined heuris-
tics, the field has shifted from raw computation
to more sophisticated modeling (Campbell et al.,
2002; Stockfish Developers, 2025). Inspired by Al-
phaGo (Silver et al., 2016) and AlphaZero (Silver
et al., 2017), the chess community integrated neural
network evaluation modules (e.g., NNUE), giving
rise to hybrid engines like Pikafish (Pikafish Devel-
opers, 2025) that combine deep feature extraction
with classical search, improving decision-making
in complex positions. As chess engines now sur-
pass human capabilities, research has shifted from
human competition to using game tasks to assess
planning, causal reasoning, and structural general-
ization in general-purpose AI.
Recent studies have begun exploring the integra-
tion of LLMs into chess to examine their potential
in sequential decision-making and structural un-
derstanding. Systems such as ChessGPT (Feng
et al., 2023), ChessLLM (Zhang et al., 2025c),
and MATE (Wang et al., 2025) incorporate expert
moves, engine evaluations, and tactical annotations
through SFT, showing preliminary success in strate-
gic move generation and evaluation. Building on
this, we extend LLMs’ architectures to Xiangqi,
addressing its unique spatial constraints and asym-
metric rules. Our method shows improved compre-

## PDF Page 3

hension and adaptability in complex, rule-intensive
environments, contributing to research on general
strategic intelligence.
2.2 Reinforcement Learning for LLMs
Reasoning
RL has demonstrated significant potential in en-
hancing the reasoning capabilities of LLMs across
various domains such as mathematics, code gen-
eration (Zhang et al., 2025a; Chen et al., 2025;
Zhang et al., 2025b; Lin et al., 2025; Liu et al.,
2025). These tasks often require complex, multi-
step decision-making processes, which pose sub-
stantial challenges for traditional SFT. Initially,
RL from Human Feedback (RLHF) (Christiano
et al., 2017; Ouyang et al., 2022) was introduced
to align model outputs with human preferences,
addressing the limitations of purely supervised
approaches. To tackle the complexity of actor-
critic methods like Proximal Policy Optimization
(PPO) (Schulman et al., 2017), more efficient al-
ternatives have emerged. Direct Preference Opti-
mization (DPO) (Rafailov et al., 2023) simplifies
training by removing the critic component, though
its off-policy nature constrains generalization.
More recently, GRPO (Shao et al., 2024) has
improved training stability through enhanced ad-
vantage estimation techniques. Despite these ad-
vances, RL-based methods remain underexplored
in spatial strategy reasoning tasks, particularly in
complex domains such as chess and Xiangqi. In
this work, we extend GRPO by incorporating an
expert-guided reward function, aiming to leverage
RL to overcome the limitations inherent in prior
SFT-only approaches and to advance research in
this critical yet underdeveloped area.
3 Method
In this section, we provide a detailed introduction
to our proposed training framework. An overview
of our framework is illustrated in Fig.2.
3.1 Preliminary
Prior to presenting our method, we provide an
overview of Xiangqi, board and move representa-
tion, the Pikafish engine, and necessary definitions
to facilitate comprehension.
Xiangqi.Xiangqi is a traditional two-player,
fully observable, zero-sum game played on a 9×10
grid divided by a centralRiver. TheRiverdivides
the board and restricts the movement of certain
pieces. Each side has a 3×3Palaceat the rear cen-
ter, confining theKingandGuards. There are seven
piece types, each with unique movement rules. For
a comprehensive description of the piece move-
ment rules, see Appendix B.
Board Representation.The simplest way to rep-
resent Xiangqi positions is using a string called
BoardStr, which is intuitive and human-readable.
Portable Game Notation (PGN) records the entire
move sequence, making it better for computer pro-
cessing but less focused on the current position.
Forsyth-Edwards Notation (FEN) efficiently de-
scribes the entire board state and the side to move
in a single line, as shown in Fig.1. In our experi-
ments, both BoardStr and FEN are used as model
inputs to improve position understanding.
Move Representation.Moves describe a piece’s
transition from one position to another. The Chi-
nese File Format (CFF) is intuitive for humans, us-
ing four Chinese characters, but is not ideal for
computers. The Internet Chinese Chess Server
(ICCS) format represents moves by start and end
coordinates, making it more suitable for computer
processing, and was one of the first formats used
in computer systems.
Pikafish.Pikafish is an open-source high-
performance Xiangqi engine with an Elo rating
of 3954, which is far above the top human level of
around 2800, and it is used as our ground truth ref-
erence. It supports fast search and evaluation, com-
plies with standard Xiangqi protocols, and, given a
search depth or time and a position in FEN format,
returns the best move and position evaluation:
BestMove,Value=Pikafish(Cfg,FEN).(1)
For convenience, evaluation scores are positive
for Red and negative for Black. In all experiments,
we set the search depth in Cfg to 25, meaning
Pikafish searches 25 plies.
3.2 Xiangqi Dataset Construction
To effectively train and evaluate our models, it is
crucial to construct a high-quality and reliable nor-
malized dataset. We curated a large-scale corpus
of publicly available, open-source Xiangqi games
from online platforms, consisting of over hundreds
of thousands of matches in PGN format. Each
record includes comprehensive metadata and de-
tailed move sequences from both players, with a
subset containing expert commentary. The raw

## PDF Page 4

Stage 1: SFT with Board-Move Pair Data
Stage 2: SFT with data containing analysis
Stage 3: GRPO - based RL
Base 
Model
Board-Move
generated by humans
SFT
Stage1 
Model
Analysis Expert Analysis
Filter
Pikafish Engine
Check
Stage2 
Model
Stage1 
Model
Data
containing analysis
SFT
Group Computation
Xiangqi-R1
KL Divergency Advantage
…
group sampling
Calculate
<Think>
Analysis
</Think>
<Answer>
Conclusion
Move
</Answer>
Reward Design
1. Move Reward
2. Analysis Reward
3. Format Reward
b8b9 d8d3
Clear advantage for Red.
Model Input Model Output
a b c d e f g h i
0
1
2
3
4
5
6
7
8
9
d8e8（Invalid）
The format is as expected.
LoRA
LoRA
Clear advantage for Black.
Both sides are evenly matched.
Reward 𝒓
𝒓 − 𝝁
𝝀
Policy Optimization
Figure 2: Overview of our proposed framework. Stage 1: SFT with Board-Move Pair Data. Stage 2: SFT with data
containing analysis. Stage 3: A fine-grained reward function is constructed and combined with a GRPO-based RL
method to further enhance the model’s spatial strategic reasoning capabilities.
PGN data were parsed and transformed into FEN
using the open-source cchess library. This pro-
cess yielded a structured dataset in the form of
FEN–Move–Comment (optional) triplets, where
each instance represents a specific game state, the
corresponding move, and, when applicable, expert
annotations. This pipeline systematically elimi-
nates incomplete, low-quality entries, resulting in
a curated dataset that is both representative and
robust for downstream learning tasks.
Specifically, we retain only moves made by the
winning side and moves from both sides in drawn
games, excluding moves by the losing side. Al-
though winners’ moves may contain errors, these
are usually corrected by subsequent moves, lead-
ing to victory. In contrast, errors by the losing
side tend to be critical and directly result in defeat.
This filtering ensures data validity and quality. For
commentary data, we filter out comments unrelated
to the game and retain only those associated with
high-quality moves, defined as moves whose eval-
uation differs from the best move by less than a
thresholdσgood. In all experiments,σgood is set to
100, representing a narrow margin in the evaluation
system. To ensure data privacy, we use DeepSeek-
V3 (DeepSeek-AI, 2024) to remove comments con-
taining sensitive information such as player names.
The selection criteria are as follows:
_,NewValue=Pikafish(Cfg,FEN+Move),(2)
|NewValue−BestValue|≤σ good.(3)
After data preprocessing, we divide the dataset
into three training stages and a separate test set.
Stage 1 includes 5.1 million board–move pairs,
while Stages 2 and 3 contain 52.9K and 52.8K an-
notated samples with human commentary, respec-
tively. The test set consists of 2,800 high-quality
samples spanning different phases of expert-level
games. For the Stage 3 and test set, we enumerate
all possible legal moves under the given FEN and
compute the evaluation score for each move under
the same settings to facilitate assessment.
To facilitate supervised learning, we categorize
game positions based on evaluation scores provided
by the Pikafish engine. Specifically, we define a
five-class labeling scheme as follows:
Situation=



Balanced,|Value|≤σ s
Slight Adv. (R/B), σ s<|Value|<σ l
Clear Adv. (R/B),|Value|≥σ l
.
(4)
Here, Value denotes the evaluation score, where
positive values favor Red and negative values favor
Black. Based on the game analysis conventions
of Pikafish, we setσs = 100 andσl = 800 to dis-
tinguish between balanced, slightly advantageous,
and significantly advantageous positions. To im-
prove robustness and reduce sensitivity to threshold
tuning, we also introduce a simplified three-class
setting by merging the slight and clear advantage
categories into a single “Advantage” class.
3.3 Stage 1&2: SFT on Board-Move and
Analytical Data
To equip the model with preliminary reasoning ca-
pabilities, we fine-tune it using the collected dataset.

## PDF Page 5

However, only approximately 1% of the data con-
tains human-written commentary, which limits di-
rect supervision for strategic understanding. To ef-
fectively leverage this limited annotated subset, we
adopt a two-stage fine-tuning strategy. In the first
stage, we perform SFT on board–move pairs, en-
abling the model to interpret board states in textual
format and generate reasonable move suggestions.
Building upon this, the second stage further fine-
tunes the model using the commentary-annotated
data, allowing it to develop an initial ability to ana-
lyze and assess game situations. This hierarchical
training procedure helps to preliminarily enhance
the model’s spatial strategic reasoning in complex
game scenarios.
3.4 Stage 3: Expert-Guided GRPO-Based RL
and Reward Design
To further enhance the model’s spatial strategic
reasoning and generalization capabilities, we de-
compose this complex ability into three targeted
reward objectives: Rmove, encouraging accurate
move generation; Ranalysis, promoting effective
positional analysis; andRformat, enforcing consis-
tency and stability in the model’s reasoning format.
This modular reward design enables more inter-
pretable learning signals and facilitates targeted
improvements in each sub-skill.
Move Reward (Rmove).To enhance the model’s
move generation capability, we introduce a multi-
level move reward function Rmove that evaluates
the quality of the generated move at three levels:
legal, good, and best. Specifically, we define the
following indicator variables to capture these cri-
teria: rbest =I(Move=BestMove) , rgood =
I(Move=GoodMove) ,rlegal =I(Move is valid) .
All judgments are made using the professional en-
gine Pikafish. Thus, the final reward for move
generation is computed as:
Rmove =r legal +r good +r best.(5)
The definition of GoodMove is derived accord-
ing to Eq. 3. Such a reward function assigns higher
rewards to the model for producing higher-quality
move suggestions, while invalid moves receive a
reward of zero. It is worth noting that we pre-
assigned scores to all possible moves in the train-
ing positions using Pikafish in advance, so that the
model can evaluate them promptly without being
affected by Pikafish’s thinking time.
Analysis Reward (Ranalysis).To promote accu-
rate and insightful strategic analysis of the board sit-
uation, we introduce the analysis rewardRanalysis,
which evaluates whether the model’s analysis of
the current position aligns with the assessment pro-
vided by the high-quality engine Pikafish:
Ranalysis =
(
1,if the analysis is correct
0,otherwise .(6)
This reward adopts a binary scoring scheme,
where the score is determined based on whether
the model correctly performs the situation analysis
task: a correct judgment receives a reward of 1, and
0 otherwise.
Format Reward ( Rformat).The model is
prompted to produce both a strategic analysis and
a final answer. Specifically, the analysis must be
fully enclosed within <Think>...</Think> tags,
while the final answer must appear entirely within
<Answer>...</Answer> tags. The answer is ex-
pected to include a summary of the board situation
analysis and a move suggestion. Simultaneously, if
no additional content appears outside the<Think>
and <Answer> blocks, such an output is considered
well-formed and conforms to the expected reason-
ing format.
Rformat =
(
1,if the format is as expected
0,otherwise .
(7)
When the model outputs an incorrect format,
the rewards Rmove and Ranalysis cannot be prop-
erly assigned, resulting in a reward of zero. This
mechanism encourages the model to converge more
rapidly toward the desired output format.
Training Algorithm.As illustrated in Fig. 2, we
initialize our policy with the Stage 2 model and
adopt the GRPO algorithm for training. This pro-
cess is guided by a carefully designed reward func-
tion as described above. Specifically, GRPO sam-
ples a group of candidate outputs for each state and
computes the group-relative advantage to optimize
the policy. Meanwhile, the Stage 2 model serves
as a reference to calculate the Kullback-Leibler
divergence between the updated policy and the ref-
erence, acting as a regularization term to prevent
the policy from deviating excessively from the orig-
inal distribution. This training framework effec-
tively balances relative performance improvements
among candidates and overall consistency with the

## PDF Page 6

Models
Move Suggestion Situation Analysis
legal@1 legal@3 good@1 good@3 best@1 best@3 3-class@1 3-class@3 5-class@1 5-class@3
Direct Answer Model
Qwen-2.5-7B-Instruct 0.0121 0.0468 0.0043 0.0104 0.0007 0.0011 0.0032 0.0125 0.0011 0.0050
Doubao-Lite 0.0432 0.0939 0.0111 0.0279 0.0018 0.0046 0.0246 0.0554 0.0236 0.0521
DeepSeek-V3 0.3021 0.4504 0.0864 0.1464 0.0175 0.0339 0.1225 0.1871 0.0275 0.0525
Doubao-Pro-1.5 0.3521 0.5350 0.1046 0.1918 0.0279 0.0529 0.2014 0.3446 0.1375 0.2432
Reasoning Model
R1-Distill-Qwen-7B 0.0129 0.0225 0.0039 0.0086 0.0000 0.0007 0.0082 0.0150 0.0061 0.0121
DeepSeek-R1 0.5982 0.8943 0.1825 0.3650 0.0664 0.1671 0.2043 0.3736 0.1054 0.2221
Doubao-Pro-1.5-Think 0.7721 0.9354 0.2282 0.3829 0.0829 0.1636 0.4039 0.6696 0.2486 0.4729
Supervised Fine-Tuning Model
SFT-Stage1-7B 0.9221 0.9361 0.4486 0.4721 0.19360.2086 - - - -
SFT-Stage2-7B 0.8643 0.9693 0.3525 0.5257 0.1189 0.2321 0.4311 0.6539 0.3886 0.5914
Xiangqi-R1-7B (Ours) 0.9521 0.9721 0.4607 0.5375 0.1814 0.2489 0.6286 0.6868 0.6104 0.6646
Table 1: Performance comparison of various models on the Xiangqi dataset. The table reports results on two
subtasks: Move Suggestion and Situation Analysis. Metrics for Move include legal@k, good@k, and best@k, while
Analysis is evaluated using 3-class@k and 5-class@k accuracy. Models are grouped into Direct Answer Models
and Reasoning Models. The best results are highlighted in bold, and the second-best are underlined. Our proposed
Xiangqi-R1-7B achieves state-of-the-art performance across most metrics.
reference model, ensuring both effectiveness and
stability during optimization.
4 Experiments
4.1 Experimental configurations
Dataset.The Xiangqi dataset is organized into
three training stages and one test phase. Stage 1
adopts a board-move format with 5.1M samples.
Stage 2 uses a board-analysis-move format with
52.9K samples. Stage 3 employs a board-move-
value format, where value scores are computed for
all legal moves, totaling 52.8K samples. The test
set consists of 2.8K samples. Details of the dataset
construction are described in a preceding section.
Baseline.As shown in Tab. 1, our experiments
evaluate several state-of-the-art LLMs, particularly
those with strong support for Chinese (with Board-
Str represented in Chinese). We categorize these
models into two groups: Direct Answer Models
and Reasoning Models. The evaluated models in-
clude the latest versions from the Qwen (Team,
2024), DeepSeek (Guo et al., 2025; DeepSeek-
AI, 2024), and Doubao (Seed et al., 2025) series.
Our model, Xiangqi-R1-7B, is fine-tuned based on
Qwen-2.5-7B-Instruct.
Hyperparameters.All experiments were con-
ducted on 4 * A6000 GPUs. In the training phase,
we employed DeepSpeed ZeRO-2 (Rasley et al.,
2020; Rajbhandari et al., 2021) and LoRA (Hu
et al., 2022) to mitigate GPU memory consump-
tion. We use the TRL library to implement training
with the GRPO algorithm. Details on the configu-
rations can be found in the Appendix A.
4.2 Evaluation Metrics
We evaluate the performance of models on two
tasks:Move SuggestionandSituation Analy-
sis. For the Move Suggestion task, we adopt three
sampling-based metrics to quantify the model’s ef-
fectiveness. Specifically,legal@kmeasures the
probability that at least one valid move is gener-
ated withink samples.good@kassesses whether
at least one high-quality move, as detailed in Eq. 3.
best@kcaptures the likelihood that the model pro-
duces the best move within k attempts. For the
Situation Analysis task, we employ classification-
based metrics to evaluate the model’s ability to
assess game situations. The3-class@kmetric cat-
egorizes each situation into one of three strategic
outcomes: advantage to Red, balanced, or advan-
tage to Black. To enable a more fine-grained anal-
ysis, we further introduce the5-class@kmetric,
which distinguishes between five categories: sig-
nificant advantage to Red, slight advantage to Red,
balanced, slight advantage to Black, and signif-
icant advantage to Black. Notably, we evaluate
Situation Analysis only when the model produces
a valid move, since an invalid move shows a lack
of basic game understanding, making any correct
assessment likely accidental.
4.3 Main Results
Despite strong performance on many NLP tasks,
mainstream LLMs show clear limitations in Xi-
angqi.Tab. 1 provides a comprehensive eval-

## PDF Page 7

Models
Move Suggestion Situation Analysis
legal@1 legal@3 good@1 good@3 best@1 best@3 3-class@1 3-class@3 5-class@1 5-class@3
Qwen-2.5-7B-Instruct 0.0121 0.0468 0.0043 0.0104 0.0007 0.0011 0.0032 0.0125 0.0011 0.0050
SFT-Stage2-7B 0.8643 0.9693 0.3525 0.5257 0.1189 0.2321 0.4311 0.6539 0.3886 0.5914
Xiangqi-R1-7B (Ours) 0.95210.9721 0.46070.5375 0.18140.2489 0.62860.6868 0.6104 0.6646
w/o.R move 0.8736 0.9657 0.3654 0.5300 0.1296 0.2364 0.5721 0.6643 0.5575 0.6457
w/o.R analysis 0.9464 0.9761 0.4375 0.5443 0.1664 0.2575 0.48460.6911 0.4446 0.6318
w/o.R move,R analysis 0.8914 0.9700 0.3644 0.5346 0.1318 0.2550 0.4457 0.6607 0.4043 0.5979
Table 2: Performance comparison on move suggestion and situation analysis metrics. The ablation results demon-
strate the impact of removing specific reward components.
uation of representative LLMs, spanning from
lightweight 7B to ultra-large 671B parameter mod-
els, on these subtasks. Our results show a clear
trend: Direct Answer Models that generate re-
sponses without explicit reasoning perform poorly
across all scales. For example, Qwen-2.5-7B-
Instruct reaches only 0.012 in legal@1, and even
larger models such as DeepSeek-V3 achieve only
0.302. These low scores show that such mod-
els struggle with basic rule-compliant reasoning.
In contrast, Reasoning Models outperform Direct
Answer models on both subtasks, particularly on
legal@k, reflecting better legal move generation.
However, they still have difficulty producing high-
quality moves, as indicated by lower good@k and
best@k scores. The situation analysis task is even
more challenging, and both model types perform
poorly, with accuracy far below expectations.
By contrast, most human players familiar with
the rules achieve nearly 100% valid moves. This
large gap highlights a significant limitation in cur-
rent LLMs’ spatial strategic reasoning. The results
suggest that merely scaling model size is insuffi-
cient; integrating domain knowledge and structured
reasoning is essential to improve performance in
complex, rule-heavy environments.
Our methods significantly enhance the model’s
spatial strategic reasoning capabilities, includ-
ing move suggestion and situation analysis.As
shown in Tab. 1, our method significantly boosts
a 7B model to outperform many mainstream mod-
els, including those up to 671B parameters. In
the SFT-Stage1 phase, by fine-tuning on 5 mil-
lion samples, the model achieves a legal@1 score
of 0.922, indicating that it can reliably generate
valid, rule-compliant moves. In SFT-Stage2, we
further increase the task complexity by requiring
the model to provide both move suggestions and
situation analysis simultaneously. This introduces
a new challenge and slightly reduces move sugges-
tion accuracy, but the model improves in situation
analysis, showing enhanced reasoning under more
complex objectives.
Building on this, Xiangqi-R1-7B, integrates
expert-guided RL, achieving substantial improve-
ments on both subtasks. Notably, situation analysis
performance shows a significant boost, confirm-
ing the effectiveness of our approach. These re-
sults demonstrate that a relatively small 7B model
with domain-specific training and iterative self-play
can outperform much larger models. Our findings
suggest that while general-purpose LLMs struggle
with complex spatial reasoning tasks like Xiangqi,
specialized training and structured learning can
unlock their potential. Applying this approach to
larger models may yield even greater gains.
4.4 Ablation study
Tab. 2 presents the results of our ablation study
on the two core tasks. Compared with the vanilla
model and the model fine-tuned only with super-
vised data (SFT-Stage2), our proposed Xiangqi-
R1-7B achieves significantly better performance
across all metrics, validating the effectiveness of
our reward design. We further perform controlled
ablations to isolate the impact of each reward com-
ponent. When removing the move-related reward
Rmove, the model’s performance on the move sug-
gestion task drops substantially, particularly on
metrics like legal@1 (from 0.952 to 0.874) and
best@1 (from 0.181 to 0.130). This demonstrates
thatRmove plays a critical role in helping the model
generate legal and high-quality moves. On the
other hand, removing the situation analysis re-
wardRanalysis leads to a noticeable performance
degradation in the situation analysis task. Specifi-
cally, the 3-class@1 and 5-class@1 accuracies drop
by approximately 14.4% and 16.6%, respectively.
This confirms thatRanalysis is essential for enhanc-
ing the model’s reasoning ability. The ablation
results demonstrate that our reward design is not
only effective in improving spatial strategic reason-

## PDF Page 8

5 10 15 20 25 30
Number of pieces on the board
0.2
0.4
0.6
0.8
1.0Accuracy
Pass
Good
Best
Analysis(3-class)
Analysis(5-class)
Average
Figure 3: Performance of Xiangqi-
R1 across piece counts.
5 10 15 20 25 30
Number of pieces on the board
0.00
0.05
0.10
0.15
0.20
0.25
0.30Accuracy Difference
Pass
Good
Best
Analysis(3-class)
Analysis(5-class)
Figure 4: Xiangqi-R1 vs. Stage2:
performance by piece count.
Rook Pawn Knight Cannon King Guard Elephant
0
5
10
15
20
25
30
35
40Usage (%)
0.800
0.825
0.850
0.875
0.900
0.925
0.950
0.975
1.000
Accuracy
Usage (%)
Accuracy
Figure 5: Xiangqi-R1 accuracy
and usage by piece type.
ing, but also that each reward term serves a distinct
and synergistic function in training.
4.5 Further analysis
Our experiments show that piece count signifi-
cantly affects model performance.We evaluate
the model on 2,800 test positions spanning 5–32
pieces. Fig. 3 reports top-1 scores for three key
metrics across these ranges. The legal@1 metric
remains consistently high (around 0.95) with min-
imal variance, indicating that the model almost
always generates legal moves. However, best@1
performance decreases notably in mid-range piece
counts, roughly corresponding to the middlegame,
likely due to increased complexity and strategic
demands. A similar trend appears in good@1, with
significant performance drops between 19 and 28
pieces. All three metrics reach their peak at high
piece counts, typical of the opening.
In contrast, both situation-analysis metrics show
a steady decline as piece count decreases. We at-
tribute this to the rising difficulty of evaluating later-
game positions, where smaller margins for error
make each decision more consequential. Even so,
the model performs strongly in the opening phase,
where the game is more structured and predictable.
RL improves model performance across piece
counts, with notable gains in situation analysis.
We compared ours model Xiangqi-R1 with the SFT-
Stage2 model across different stages of the game,
as shown in Fig. 4. Our findings show that Xiangqi-
R1 outperforms the SFT-Stage2 model on almost
all metrics throughout the various game stages.
Specifically, the legal@1 and good@1 metrics ex-
hibit gains close to 10% at each stage, demonstrat-
ing the effectiveness of our approach. In contrast,
the best@1 metric shows a more limited improve-
ment of around 5% during the midgame phase. As
discussed earlier, the complexity of the game state
is highest in this stage, making it challenging for
a 7B model. We believe that increasing the model
size could further enhance reasoning performance
during complex stages.
Remarkably, metrics related to situation analysis
show gains of 15%–30%, underscoring the model’s
strong potential in position evaluation, effectively
enhanced by our reward design. However, it is
worth noting that the improvements across all met-
rics during the opening phase are relatively modest,
primarily because the SFT-Stage2 model already
performs well in this stage.
Xiangqi-R1 shows significantly better profi-
ciency with high-usage offensive pieces than
with rule-bound defensive ones.We systemati-
cally evaluate LLM performance in executing ac-
tion commands for various Xiangqi pieces based on
success rates and usage frequencies. The model per-
forms well on frequently used pieces with simple
movement rules, such as thePawnandRook, but
its success rates decline for pieces with stricter or
more context-dependent rules, including theKing
andElephant.
In particular, theKingshows the lowest success
rate (0.859). Although its movement appears sim-
ple, strict constraints such as avoiding direct con-
frontation with the opposingKingand restrictions
when in check require precise recognition of the
board state, and errors often arise from misinterpret-
ing these rules. This underscores the complexity of
the task. Nevertheless, our method substantially im-
proves performance, achieving an overall success
rate above 95% across all piece types.
5 Conclusion
In this paper, we introduce Xiangqi-R1, a 7B-
parameter model tailored for spatial strategic rea-
soning in Chinese Chess. Our multi-stage training
framework integrates large-scale expert-annotated
data, engine evaluations, and GRPO-based re-
inforcement learning with multi-dimensional re-
wards. Experiments show that Xiangqi-R1 signif-
icantly outperforms much larger general-purpose

## PDF Page 9

LLMs in move legality and strategic analysis. This
work establishes a strong basis for advancing strate-
gic intelligence in complex spatial domains.
6 Limitations
Due to computational resource constraints, our ex-
periments were limited to 7B-parameter model.
And we only employed text-based LLMs, which
currently cannot process visual board inputs. In
full-game experiments, we observed that neither
our model nor general-purpose LLMs could re-
liably complete an entire game, highlighting the
intrinsic difficulty of the task and the current model
limitations. Nevertheless, our approach offers a
promising direction for this field. Future work will
focus on improving endgame reasoning, incorpo-
rating visual input, and enhancing full-game play
capability.
References
Murray Campbell, A Joseph Hoane Jr, and Feng-hsiung
Hsu. 2002. Deep blue.Artificial intelligence, 134(1-
2):57–83.
Yuhao Chen, Yuanjie Lyu, Shuochen Liu, Chao Zhang,
Junhui Lv, and Tong Xu. 2025. Think wider, de-
tect sharper: Reinforced reference coverage for
document-level self-contradiction detection. InPro-
ceedings of the 2025 Conference on Empirical Meth-
ods in Natural Language Processing, pages 1273–
1288.
Paul F Christiano, Jan Leike, Tom Brown, Miljan Mar-
tic, Shane Legg, and Dario Amodei. 2017. Deep
reinforcement learning from human preferences. In
Advances in Neural Information Processing Systems,
volume 30.
Tianzhe Chu, Yuexiang Zhai, Jihan Yang, Shengbang
Tong, Saining Xie, Dale Schuurmans, Quoc V . Le,
Sergey Levine, and Yi Ma. 2025. Sft memorizes,
rl generalizes: A comparative study of foundation
model post-training.
DeepSeek-AI. 2024. Deepseek-v3 technical report.
Xidong Feng, Yicheng Luo, Ziyan Wang, Hongrui Tang,
Mengyue Yang, Kun Shao, David Mguni, Yali Du,
and Jun Wang. 2023. Chessgpt: Bridging policy
learning and language modeling. InAdvances in
Neural Information Processing Systems, volume 36,
pages 7216–7262.
Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song,
Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma,
Peiyi Wang, Xiao Bi, et al. 2025. Deepseek-r1: In-
centivizing reasoning capability in llms via reinforce-
ment learning.
Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan
Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang,
Weizhu Chen, et al. 2022. Lora: Low-rank adap-
tation of large language models. InInternational
Conference on Learning Representations.
Luxi Lin, Zhihang Lin, Zhanpeng Zeng, and Rongrong
Ji. 2025. Speculative decoding reimagined for multi-
modal large language models.
Shuochen Liu, Pengfei Luo, Chao Zhang, Yuhao Chen,
Haotian Zhang, Qi Liu, Xin Kou, Tong Xu, and En-
hong Chen. 2025. Look as you think: Unifying rea-
soning and visual evidence attribution for verifiable
document rag via reinforcement learning.
Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida,
Carroll Wainwright, Pamela Mishkin, Chong Zhang,
Sandhini Agarwal, Katarina Slama, Alex Ray, et al.
2022. Training language models to follow instruc-
tions with human feedback. InAdvances in Neural
Information Processing Systems, volume 35, pages
27730–27744.
Pikafish Developers. 2025. Pikafish: A Stockfish
Variant for Chess Engines. https://github.com/
official-pikafish/Pikafish. Accessed: 2025-
06-01.
Rafael Rafailov, Archit Sharma, Eric Mitchell, Christo-
pher D Manning, Stefano Ermon, and Chelsea Finn.
2023. Direct preference optimization: Your language
model is secretly a reward model. InAdvances in
Neural Information Processing Systems, volume 36,
pages 53728–53741.
Samyam Rajbhandari, Olatunji Ruwase, Jeff Rasley,
Shaden Smith, and Yuxiong He. 2021. Zero-infinity:
Breaking the gpu memory wall for extreme scale
deep learning. InProceedings of the international
conference for high performance computing, network-
ing, storage and analysis, pages 1–14.
Jeff Rasley, Samyam Rajbhandari, Olatunji Ruwase, and
Yuxiong He. 2020. Deepspeed: System optimiza-
tions enable training deep learning models with over
100 billion parameters. InProceedings of the 26th
ACM SIGKDD International Conference on Knowl-
edge Discovery & Data Mining, pages 3505–3506.
John Schulman, Filip Wolski, Prafulla Dhariwal, Alec
Radford, and Oleg Klimov. 2017. Proximal policy
optimization algorithms.
ByteDance Seed, Jiaze Chen, Tiantian Fan, Xin Liu,
Lingjun Liu, Zhiqi Lin, Mingxuan Wang, Chengyi
Wang, Xiangpeng Wei, Wenyuan Xu, et al. 2025.
Seed1.5-thinking: Advancing superb reasoning mod-
els with reinforcement learning.
Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu,
Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan
Zhang, Y . K. Li, Y . Wu, and Daya Guo. 2024.
Deepseekmath: Pushing the limits of mathematical
reasoning in open language models.

## PDF Page 10

David Silver, Aja Huang, Chris J Maddison, Arthur
Guez, Laurent Sifre, George Van Den Driessche, Ju-
lian Schrittwieser, Ioannis Antonoglou, Veda Pan-
neershelvam, Marc Lanctot, et al. 2016. Mastering
the game of go with deep neural networks and tree
search.nature, 529(7587):484–489.
David Silver, Julian Schrittwieser, Karen Simonyan,
Ioannis Antonoglou, Aja Huang, Arthur Guez,
Thomas Hubert, Lucas Baker, Matthew Lai, Adrian
Bolton, et al. 2017. Mastering the game of go without
human knowledge.nature, 550(7676):354–359.
Stockfish Developers. 2025. Stockfish: An
Open-Source Chess Engine. https://github.
com/official-stockfish/Stockfish. Accessed:
2025-06-01.
Qwen Team. 2024. Qwen2 technical report.
Shu Wang, Lei Ji, Renxi Wang, Wenxiao Zhao, Haokun
Liu, Yifan Hou, and Ying Nian Wu. 2025. Explore
the reasoning capability of llms in the chess testbed.
An Yang, Anfeng Li, Baosong Yang, Beichen Zhang,
Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao,
Chengen Huang, Chenxu Lv, et al. 2025. Qwen3
technical report.
Chao Zhang, Yuhao Wang, Derong Xu, Haoxin Zhang,
Yuanjie Lyu, Yuhao Chen, Shuochen Liu, Tong Xu,
Xiangyu Zhao, Yan Gao, Yao Hu, and Enhong Chen.
2025a. Tearag: A token-efficient agentic retrieval-
augmented generation framework.
Qingyu Zhang, Chunlei Xin, Xuanang Chen, Yaojie Lu,
Hongyu Lin, Xianpei Han, Le Sun, Qing Ye, Qian-
long Xie, and Xingxing Wang. 2025b. Ai-salesman:
Towards reliable large language model driven tele-
marketing.
Yinqi Zhang, Xintian Han, Haolong Li, Kedi Chen, and
Shaohui Lin. 2025c. Complete chess games enable
llm become a chess master.
A Hyperparameters
All experiments were conducted on 4 * NVIDIA
A6000 GPUs. The training process consists of
three stages: (1) fine-tuning the model to pre-
dict legal moves, enabling it to learn fundamen-
tal spatial rules; (2) incorporating strategic anno-
tations to enhance decision-making capabilities;
and (3) applying RL with GRPO based on multi-
dimensional reward signals to improve reasoning
ability. Specifically, we initialized from Qwen-2.5-
7B-Instruct and, across all three training stages,
employed BF16 mixed-precision training, gradient
checkpointing, and the DeepSpeed ZeRO-2 opti-
mization strategy with CPU offloading to improve
training efficiency and reduce GPU memory con-
sumption. During the evaluation phase, we used the
default inference settings and setmax new tokensto
2048. The specific parameter settings are detailed
in Tab. 3. Algorithm A outlines the pseudocode for
training the Xiangqi-R1.
Stage Parameter Value
Stage 1: SFT
learning rate 1e-4
batch Size 64
gradient acc steps 4
epochs 1
lora rank (r) 16
lora scaling (α) 32
lora dropout 0.1
Stage 2: SFT
learning rate 1e-4
batch size 32
gradient acc steps 2
epochs 3
lora rank (r) 16
lora scaling (α) 32
lora dropout 0.1
Stage 3: RL
learning rate 1e-4
batch size 8
gradient acc steps 4
epochs 2
lora rank (r) 16
lora scaling (α) 32
lora dropout 0.1
rollout 8
Table 3: Hyperparameter Settings for Training.
B Xiangqi
Xiangqi, also known as Chinese Chess, is a tradi-
tional two-player, deterministic, fully observable,
zero-sum board game. The game is played on a
9×10 grid whose geometry is distinguished by
a centralRiverthat divides the two sides and im-
poses movement constraints on specific piece types.
Each player controls seven distinct types of pieces,
each endowed with unique movement and capture
mechanics. A 3×3 Palaceis located at the center
of each player’s back rank, restricting the move-
ment of theKingand theGuards. The objective
of the game is to checkmate the opponent’s King.
The detailed movement rules of all piece types are
summarized in Table 5.

## PDF Page 11

Algorithm 1Three-Stage Xiangqi Model Training
Pipeline
Split datasetD→{D Stage1,D Stage2,D Stage3}
Stage 1: SFT with Board-Move Data
foreach game stated∈D Stage1 do
Filter datad by checking move legality and board valid-
ity
Convert filtered data into (Board, Move) pairs
end for
Train initial modelπinit on curated dataDStage1 via SFT to
obtain policyπ Stage1
Stage 2: SFT with Expert Commentary
foreach game stated∈D Stage2 do
Apply LLM-based rewriting to anonymize expert com-
mentary
Filter data using predefined quality and formatting rules
Convert into (Board, Move, Comment) triplets
end for
Train modelπStage1 on verified dataDStage2 via SFT to ob-
tain policyπ Stage2
Stage 3: Reinforcement Learning with GRPO
foreach training iterationdo
Sample a batch of game statesd∼D Stage3
UseπStage2 to generate move suggestions and correspond-
ing analyses
Compute total rewardR=R move +R analysis +R format
Update model using GRPO:π Stage3←π Stage2
end for
Set final policyπ final←π Stage3
returnπ final (Xiangqi-R1)
C Data Collection
To efficiently train and evaluate Xiangqi-R1, we
constructed a high-quality, standardized Xiangqi
dataset. Given the large scale of the data, we plan
to release anonymized dataset publicly in a manner
that is appropriate. The dataset primarily origi-
nates from several publicly accessible professional
Xiangqi game record platforms, which provide ex-
tensive match logs from high-level players. Below,
we describe the key strategies and procedures em-
ployed during data collection, cleaning, transfor-
mation, and filtering.
C.1 Data Sources and Initial Filtering
We collected a total of182,342game records, all
standardized in the Xiangqi Portable Game No-
tation (PGN) format. Each record contains the
complete game process, move sequences, game
results, and, in some cases, expert commentary
and annotations. To ensure data integrity and us-
ability, we excluded records with erroneous move
sequences, unparseable moves, or missing result la-
bels (win, loss, or draw). After this initial cleaning,
we retained a high-quality subset of PGN data for
subsequent processing.
C.2 Data Structure Transformation
To facilitate model training and engine analysis,
the original PGN data were uniformly converted
to Forsyth–Edwards Notation (FEN) format. Each
move was represented as a triplet (FEN, Move,
Comment). This transformation was conducted
using the open-source tool cchess, which automat-
ically parses moves and generates position encod-
ings. During the conversion, we performed the
following structured processing:
• Generated the current position’s FEN and the
corresponding move for each turn;
• Retained expert commentary in the Comment
field when available, otherwise left it empty;
• Treated each record as an independent sample to
facilitate state-specific predictive learning.
Additionally, we preserved only the moves made
by the winning side in decisive games, as well as
all moves from both sides in drawn games. This
approach is based on the observation that although
the winning side’s moves may contain errors, their
overall move logic tends to be reasonable, and mis-
takes are often corrected in later stages. Conversely,
the losing side’s errors tend to be decisive. This
filtering resulted in6,919,633samples.
C.3 Data Processing and Partitioning
To protect user and player privacy, we applied the
LLMs DeepSeek-V3 to sanitize commentary con-
tent by automatically detecting and removing sensi-
tive information such as real names, locations, and
event details.
Furthermore, we excluded comments that did not
contain any Xiangqi-related keywords (e.g., “red,”
“black,” “rook,” “knight,” “cannon,” etc.). Only
expert comments related tohigh-quality moves
were retained. We defined GoodMove as those
whose evaluation value NewValue, computed by
the Pikafish engine (set to depth 25 in our experi-
ments), is within 100 centipawns of the best move’s
evaluation BestValue under given parameters, as
formalized in Eq. 3.
Following these preprocessing steps, we parti-
tioned the dataset into three training stages and one
independent test set. To support position evaluation
tasks, we used Pikafish evaluation scores to label
positions in Stage 2 and Stage 3. Additionally, we
constructed a three-class labeling scheme by merg-
ing the “slight advantage” and “clear advantage”
categories into a unified “advantage” class, as for-
malized in Eq. 4. The test set consists of 2,800

## PDF Page 12

carefully selected high-quality samples, with 50
positions each for red and black sides, spanning
piece counts between 5 and 32.
The final data partitioning is summarized as fol-
lows:
• Stage 1:5,109,543 (FEN, Move) samples for
basic move prediction training;
• Stage 2:52,913 (FEN, Move, Comment) anno-
tated samples for situation analysis and decision-
making;
• Stage 3:52,800 (FEN, Move, Comment, Score)
annotated samples focusing on enhancing rea-
soning stability;
• Test Set:2,800 high-quality samples covering
opening, midgame, and endgame phases, for
model evaluation.
It is worth noting that in Stage 3 and the test
set, all legal moves for each FEN position were ex-
haustively enumerated, and their evaluation scores
computed via Pikafish to facilitate subsequent eval-
uation, analysis, and classification tasks.
D Prompt
In this section, we present the prompts used in
our experiments, which were originally written in
Chinese. For ease of reading, we provide their
English translations. It is worth noting that during
Stage 1 of training, we omit the Situation Analysis
section in Fig. 7, as the model is only required to
generate what it considers the best move at this
stage.
E Baseline
Our results demonstrate that Xiangqi-R1 consis-
tently outperforms open-source models of compa-
rable or larger scales. Among these baseline mod-
els, some were accessed via API calls while others
were locally deployed. All API-based models were
accessed through the V olcano Engine platform, us-
ing official endpoints provided by the respective
model developers. The specific version numbers
of all models used in our experiments are listed
below.
Model Size Version (or Hugging Face ID)
API Access
R1-Distill-Qwen-7B 7B r1-distill-qwen-7b-250120
Doubao-Lite - doubao-1-5-lite-32k-250115
Doubao-Pro-1.5 - doubao-1-5-pro-32k-250115
Doubao-Pro-1.5-Think - doubao-1-5-thinking-pro-250415
DeepSeek-V3 671B deepseek-v3-250324
DeepSeek-R1 671B deepseek-r1-250528
Local Deployment
Qwen-2.5-7B-Instruct 7B Qwen/Qwen2.5-7B-Instruct
Xiangqi-R1-7B (Ours) 7B -
Table 4: Model list used in our evaluation, grouped by
access method.
Task Description:
Please revise the following Xiangqi (Chi-
nese Chess) commentary sentences. With-
out changing the original meaning or key
technical terms, improve the sentence struc-
ture and punctuation for clarity and fluency.
Additionally, remove any irrelevant infor-
mation (e.g., personal background or unre-
lated context).
Output Format:
{’comment’: ’Revised sentence’}
Figure 6: Prompts used to filter out irrelevant content.

## PDF Page 13

Piece Movement Rule
KingMoves one point orthogonally within thePalace; must not be placed in direct line of sight with the opposing King.
RookMoves any number of unobstructed points orthogonally.
KnightMoves one orthogonal step followed by one diagonal step; the move is invalid if the orthogonal “leg” is blocked.
CannonMoves like a Rook in non-capturing moves; captures by leaping over exactly one intervening piece.
ElephantMoves two points diagonally; cannot cross the River and is blocked if the midpoint is occupied.
GuardMoves one point diagonally and must remain inside the Palace.
PawnMoves one point forward; after crossing the River, it may also move one point horizontally.
Table 5: Movement rules of Xiangqi pieces.
You are a Xiangqi (Chinese Chess) master. Below is the current game position. Please analyze the
situation and recommend the best next move.
Task Requirements:
- Evaluate the current position using one of the following: balanced, slight advantage for Red,
slight advantage for Black, significant advantage for Red, or significant advantage for Black.
- Recommend your best next move.
Xiangqi Rules (Summary):
- Xiangqi is a two-player strategy game with 16 pieces per side. Players take turns, and the goal is
to checkmate the opponent.
- K/k (King): moves one step vertically or horizontally within the palace; cannot face the opposing
king directly across the board.
- A/a (Guard): moves one step diagonally within the palace.
- B/b (Elephant): moves two steps diagonally, cannot cross the river, and cannot move if the
midpoint (elephant eye) is occupied.
- N/n (Knight): moves in an L-shape (one step straight, then one step diagonal); cannot move if the
straight path is blocked.
- R/r (Rook): moves any number of steps along a straight line.
- C/c (Cannon): moves like a chariot but captures only by jumping over exactly one piece.
- P/p (Pawn): moves one step forward before crossing the river, and may move sideways after
crossing, but never backward.
Move Format (ICCS):
- ICCS (Internet Chinese Chess Server) notation uses a four-character format: starting position +
ending position.
- Columns (files) are labeled a–i (left to right), and rows (ranks) are 0–9 (bottom to top).
- Example: ‘h2e2‘ means moving the piece from square h2 to e2.
FEN Explanation:
- The board layout is represented in Forsyth–Edwards Notation.
- Lowercase letters = Black pieces; uppercase = Red.
- Piece codes: K/k (King), A/a (Guard), B/b (Elephant), N/n (Knight), R/r (Rook), C/c (Cannon),
P/p (Pawn).
- Numbers represent consecutive empty squares; slashes separate the 10 ranks.
- ‘w‘ means Red to move; ‘b‘ means Black to move.
Board FEN:<FEN>
Text Description of Board:<Board Text>
Model Answer: Please return your analysis and best move using the following format:
Situation Analysis: xxxx
Best Move: xxxx
Figure 7: Prompts designed for model training and evaluation.
