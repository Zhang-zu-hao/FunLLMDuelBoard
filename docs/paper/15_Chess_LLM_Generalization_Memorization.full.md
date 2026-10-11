# Generalization or Memorization? Brittleness Testing for Chess-Trained Language Models

Source: https://arxiv.org/abs/2605.17565v1

Local PDF: [15_Chess_LLM_Generalization_Memorization.pdf](15_Chess_LLM_Generalization_Memorization.pdf)

This is automatically extracted PDF text, not an author-provided Markdown version. Reading order, equations, tables, ligatures, and figures may be imperfect. Use the original PDF for authoritative content and pagination.

## PDF Page 1

Generalization or Memorization? Brittleness Testing
for Chess-Trained Language Models
Ethan Tang
School of Computing and Augmented Intelligence
Arizona State University
Tempe, AZ 85281
ejtang@asu.edu
Abstract
Recent work has fine-tuned language models on chess data and reported high
benchmark scores as evidence that the resulting models can understand the rules of
chess, play full chess games at a professional level, or generate human-readable
explanations grounded in expert knowledge. We train KinGPT, a 25M-parameter
character-level language model trained only on (position, best-move) pairs, who ex-
ceeds 3B-parameter ChessGPT on a 600-puzzle mate-in-N suite and 4B-parameter
C1-4B over a 20-theme puzzle benchmark. We examine several claims made in
existing literature regarding chess-trained language models and assert that their
impressive benchmark performance is largely explained by pattern-matching. We
also demonstrate how LLM-Modulo, a verifier-in-the-loop framework, raises Red-
Pajama 3B’s best move accuracy from 1.2% to 21.2% and move generation validity
from 19.3% to 95.3% on mate-in-N chess puzzles, comparable to gains achieved
from ChessGPT’s fine-tuning on chess-specific web corpora at a fraction of the cost.
Our results illustrate how pairing a general LLM with an external verifier offers
a more flexible alternative to directly training on synthetic data for well-defined
domains. We open source all training/evaluation code, datasets, puzzle samples,
and KinGPT model checkpoints for reproducibility.
1 Introduction
Chess has been commonly referred to as the drosophila of artificial intelligence McCarthy [1990] due
to its rules providing a simple, well-defined domain for testing. With the advent of GPT-3 in 2020
Brown et al. [2020], followed by the introduction of RLHF to capture user preferences Ouyang et al.
[2022] and CoT/RLVR to elicit reasoning-like behavior Wei et al. [2022], DeepSeek-AI et al. [2025],
chess has become an attractive testbed for modeling the capabilities of language models.
Starting in 2023, several attempts to distill general chess ability into language models have garnered
significant interest, claiming language models are capable of learning the basic rules of chess and
obtaining the ill-defined property of “chess understanding”. We demonstrate that KinGPT, a 25M-
parameter language model with no capability beyond the domain of chess puzzles, outperforms recent
open-sourced chess-trained language models at a large sample of beginner-level puzzles, showcasing
that strong performance in chess benchmarks via pattern-matching does not generalize to a deeper
understanding of the game. We also discuss several methodological gaps made in the current literature
and propose KinGPT as a baseline model for evaluating chess-trained language models on the domain
of chess puzzles. Finally, we highlight the efficacy of the LLM-Modulo framework applied to the
chess puzzle domain, illustrating how verifier-in-the-loop methods provide substantial gains to both
move generation validity and accuracy for general language models and yield comparable gains for
specialized language models.
Preprint.
arXiv:2605.17565v1  [cs.AI]  17 May 2026

## PDF Page 2

2 Related work
Feng et al. [2023] fine-tuned the RedPajama-3B-base model Computer [2023] on a large scale web
corpora of human/engine chess games, puzzles, annotations, and chess websites. Evaluating their
model on several benchmarks in the chess domain, ChessGPT achieved ~71.4% accuracy on a set
of checkmate-in-1 puzzles, providing a prime example of “the model’s capacity to comprehend and
apply the rules of chess” (p. 9).
Zhang et al. [2025] fine-tuned the OpenLLaMa-3B-V1 model Geng and Liu [2023], Touvron et al.
[2023] on a large corpus of (position, best move) pairs from Stockfish-labeled human and self-
play games, achieving close to perfect (99.11%) accuracy for legal move generation using pass@1
sampling. Playing full chess games is a much harder task than solving individual chess puzzles;
Zhang et al. asserted that they “[were] the only ones using a large language model for chess that can
complete full games” (p. 1). Their model, ChessLLM, achieved a performance rating of 1530 Elo1
using pass@10 sampling in 100-game matches versus Stockfish Levels 0-2, further strengthening
their claim that ChessLLM “[obtained] the extrapolation and combat capabilities of chess games”
(p. 6).
The most recent work by Z. Tang et al. [2026] introduced the Master Distillation framework and
demonstrated how it could be leveraged to “inject expert-level knowledge into compact models for
under-optimized domains” (p. 1). Z. Tang et al. fine-tuned the Qwen3-4B-Instruct-2507 model
Qwen Team [2025] on large samples of chess puzzles from the Lichess puzzle database, followed
by additional post-training via RLVR based on a binary reward of Stockfish-labeled best moves. Z.
Tang et al.’s model, C1-4B, achieved an average first-move accuracy of 48.1% on a varied set of
chess puzzle themes using pass@1 sampling along with “exhibit[ing] remarkable token efficiency,
generating solutions in roughly two orders of magnitude fewer tokens than both proprietary and
open-source baselines” (p. 6). Additionally, Z. Tang et al. hypothesized how their C1-4B model could
“generate human-readable explanations grounded in expert knowledge” (p. 9) to provide a bridge
between model proficiency and human understanding of chess via intermediate reasoning traces.
3 Our contribution
Both fine-tuning a language model and post-training on high-quality synthetic chess data (e.g. position
+ best move pairs) can be seen as methods for compiling an external verifier’s signal (e.g. a chess
engine) into a language model’s weights. The clear limitation to both methods is a lack of validity or
correctness guarantees at inference time, as their additional training on synthetic data only increases
the probability of success when asked to solve any particular chess-related task.
We train a small language model, KinGPT, on a corpus consisting purely of chess (position, best move)
pairs to provide a realistic benchmark on chess puzzle performance for future work investigating
chess-trained language models. Using KinGPT’s performance as a baseline, we examine several
claims made by Feng et al. [2023], Zhang et al. [2025], Tang et al. [2026] on the capabilities of
chess-trained language models. Additionally, we demonstrate that the LLM-Modulo framework
defined by Kambhampati et al. [2024], consisting of pairing a language model with an external
verifier, can be applied effectively to the chess domain. Finally, we discuss the significance and
implications of language models’ performance on chess-related benchmarks and how chess-trained
language models may not neatly fit the capabilities they have been ascribed.
4 KinGPT
We trained 3 variants of KinGPT, a 25M-parameter language model utilizing character-level tok-
enization, using code forked from the nanoGPT repository created by Karpathy [2025]. Each variant
was trained on a corpus consisting solely of chess (position, best move) pairs, with the only major
difference between variants being the contents of their training corpus.
1This does not match Zhang et al. [2025]’s Elo calculations, which use a game-by-game update with an undisclosed
K-factor instead of true performance rating Wikipedia [2026], Tang [2026].
2

## PDF Page 3

KinGPT-Woodpecker(named after Smith and Tikkanen [2024]) was trained on a corpus of
13,341,057 unique puzzle positions from the Lichess puzzle database (Lichess.org [2026]) for
500 billion tokens (characters). All puzzle positions used in training were filtered to ensure no
FEN-level position overlap occurred with the evaluation set of puzzles used later in Section 7.
KinGPT-Beaverwas trained on a corpus of 54,681 unique positions extracted from 1050 Stockfish
18 self-play games for 25 billion tokens. Self-play games were generated between a base version
of Stockfish 18 (depth=15, time=10s) and weaker variants utilizing the UCI Option “Skill Level”
(Stockfish Developers [2026]) at the same depth and think time.
KinGPT-Chimerawas trained on a combined corpus of 13,395,738 (position, best move) pairs from
the Woodpecker and Beaver variants for 500 billion tokens.
For more information about training configuration or inference for KinGPT models, please refer to
https://github.com/ethanjtang/KinGPT.
5 Dataset
To form the training corpus of KinGPT-Woodpecker, we performed a theme-wide split of puzzles in
the Lichess puzzle database (Lichess.org [2026]), withholding 1000 puzzles from each theme for
model evaluations. In total, 72625 total unique validation puzzles were sampled out of 74 puzzle
themes (after de-duplicating puzzles assigned multiple themes). The full training and validation
split of puzzles, including samples for each theme, can be found at https://huggingface.co/
datasets/ethanjtang/GAMBIT-lichess-puzzle-positions.
To form the training corpus of KinGPT-Beaver, we paired a base version of Stockfish 18 (SF18
Base) against weaker variants of itself using the UCI Option “Skill Level”. SF18 Base played 50
games (25 White, 25 Black) against each model variant (Levels 0-20) at depth=15 and time=10s
for each move. No opening books were used in self-play games, resulting in some overlap (~9%)
in positions between games. The full set of Stockfish 18 self-play games can be found at https:
//huggingface.co/datasets/ethanjtang/GAMBIT-stockfish18-selfplay
6 Evaluations
6.1 Models evaluated
For evaluating all language models, we extracted a random sample of n= 100 puzzles with the
following themes of “mateIn1”, “mateIn2”, and “mateIn3”. We tested the following models on the
full n= 600 suite of puzzle positions (n= 100 for mate-in-1, n= 200 for mate-in-2, n= 300 for
mate-in-3), evaluating the number of legal moves made (Eq. 3), number of accurate moves made (Eq.
1), and puzzle-wide accuracy (Eq. 2) for each model.
• OpenLLaMa 3B V1- base model of Zhang et al. [2025]’s model ChessLLM before
finetuning on chess synthetic data
• RedPajama 3B Base- base model of Feng et al. [2023]’s model ChessGPT before finetuning
on web-scale chess data
•ChessGPT- both Base and Chat variants trained by Feng et al. [2023]
•KinGPT- all 3 variants of the 25M-parameter language model (Section 4)
We also performed a theme-wide performance comparison of KinGPT-Chimera against Tang et al.
[2026]’s C1-4B model, measuring first-move accuracy on a random sample of n= 100 puzzles
from the same distribution of n= 20 themes C1-4B was evaluated on. We note that our random
sample of n= 100 puzzles is not an exact match 2, but we open source our random sample for
reproducibility at https://github.com/ethanjtang/GAMBIT/tree/main/sample_puzzles/
chimera-vs-c1-samples.
2As of 5/16/2026, puzzle samples and model checkpoints for C1-4B have not been published to their public repository at
https://github.com/CSSLab/C1
3

## PDF Page 4

6.2 Inference types
6.2.1 Overview
For the n= 300 sample of mate-in-N puzzles, we evaluate all models using normal, cheating,
pass@10, and LLM-Modulo (modulo) style prompting as follows:
• normal- Model is queried a single time (pass@1) for the best move in the given puzzle
position.
• cheating- Model is queried a single time for the best move in the given puzzle position, with
a string prepended to the prompt stating the current evaluation of the position (following the
definition in Feng et al. [2023]). For mate-in-N puzzles, this means informing the model of
the number of moves to deliver checkmate for the side-to-move.
• pass@10- Model is queried up to K= 10 times (temperature=0.7) for the best move in a
given puzzle position.
• modulo- Model is queried up to K= 10 times (temperature=0.7) for the best move in a
given puzzle position. Two hard critics gate model output, with Critic #1 checking move
validity (Is the generated move legal in the given position?) and Critic #2 checking move
accuracy (Does the generated move improve the evaluation of the original position?). Model
output must pass through both critics before being accepted. If either critic rejects a model’s
generated move, it is re-prompted with feedback on why the generated move was rejected.
Appendix A and B contain examples of model re-prompting with feedback from Critic #1
and #2.
6.2.2 LLM-Modulo loop implementation
Preliminary tests with the OpenLLaMa model yielded several issues with modulo-style prompting
which were addressed with the following optimizations. We filter “Model:” and “User:” tags
from model output to remove model-hallucinated role tags. We also re-prompt with additional
feedback only when the model makes a different move from its previously parsed output, preventing
prompt context from increasing due to feedback for repeated identical moves. Finally, we check
that the model is producing coherent responses (Eq. 3) throughout the re-prompting loop. Upon
detecting 3 consecutive parse failures, a model’s context window is reset by re-prompting it with
the original prompt with all feedback removed. This reset addresses scenarios where the iterative
feedback provided by Critics #1 and #2 is no longer effective, as the model continues to repeatedly
output invalid moves. For additional reference for modulo-style prompting, please refer to source
code at https://github.com/ethanjtang/GAMBIT/blob/main/eval_models_on_puzzles/
eval_all_models_modulo.py.
6.3 Model accuracy
For each language model, we evaluate both puzzle-wide and position-wide accuracy. Position-wide
(overall) accuracy measures how frequently a model identifies the best move across all tested puzzle
positions.
Overall Accuracy= # of correct responses
total # of positions (1)
Puzzle-wide accuracy is a harder metric than position-wide accuracy, as a puzzle is considered solved
only if the model finds the best move for all puzzle positions (e.g. A mate-in-3 puzzle requires 3
positions to be solved correctly).
Puzzle Accuracy= # of puzzles solved correctly
total # of puzzles (2)
For normal and cheating-style prompting, a model’s response is considered correct for any given
position if it matches the Lichess puzzle’s ground truth solution or is considered by Stockfish to be an
“alternatively good” solution. A move is considered to be “alternatively good” if it improves on the
4

## PDF Page 5

evaluation of the given position. For mate-in-N puzzles with a position evaluated at mate-in-N, an
alternative solution would yield a position with the evaluation of mate-in-(N-1).
For pass@10 and modulo-style prompting, a model’s response is considered correct if any of the
K= 10 responses would be considered correct under the previous definition. Puzzle-wide accuracy
is calculated similarly across all prompting types, with a puzzle considered to be solved correctly if a
model was able to find a correct solution for every puzzle position.
6.4 Model sanity
For each language model, we also evaluate sanity, which is inversely proportional to the number
of invalid model responses (move parse failures). Sanity measures the frequency models output a
legal/valid move across all tested puzzle positions.
Sanity= 1− # of invalid parses
total # of positions (3)
For normal and cheating-style prompting, a model’s response is treated as a parse failure if we are
unable to parse a valid UCI/SAN string (Chess Programming Wiki [2026]) representing a valid chess
move in the position. For pass@10 and modulo-style prompting, a model’s response is treated as a
parse failure only if allK= 10responses result in parse failures.
7 Results
7.1 Stockfish vs. KinGPT variants
Table 1: Model accuracy for Stockfish 18 and KinGPT on n= 300 mate-in-N puzzles. Stockfish 18
Base at depth=20 acts as our ground truth. All reported results use a 99% Wilson score interval.
Model Inference Puzzle Accuracy (%) Position Accuracy (%)
SF 18 Base depth=20 – –
SF 18 Base time=0.05s98.9±1.1 99.5±0.5
SF 18 Level 0 depth=2063.7±7.1 79.3±4.2
Woodpecker normal71.9±6.6 81.7±4.0
Beaver normal2.1±1.8 2.2±1.4
Chimera normal74.5±6.4 84.6±3.8
Our ground truth, Stockfish 18 Base, gives the correct move across all puzzle positions, even when
reducing inference speed down to 0.05 seconds. This validates that the many external verifiers (e.g.
chess engines) available for chess significantly outperform all open-sourced chess-trained language
models including KinGPT.
Among the KinGPT variants, Chimera performs the best followed closely by Woodpecker. Incorpo-
rating additional positions from self-play games to a corpus mainly consisting of puzzle positions
(Chimera – 84.6%) boosts performance a negligible amount compared to training on only puzzle
positions (Woodpecker – 81.7%). In contrast, Beaver, which was trained on only position + best
move pairs from Stockfish self-play games, performs poorly (2.2%) relative to the other two variants.
Beaver’s failure does not directly impugn Zhang et al. [2025]’s ChessLLM, which trained on a
substantially larger scale of Stockfish-labeled (position, best move) pairs. However, it raises the
possibility that puzzle-solving competence does not emerge cheaply from training on (position, best
move) pairs extracted from game data, despite both tasks sharing the same underlying objective of
finding the best move in any given position. We cannot test this directly: Zhang et al. [2025] provide
insufficient details for reproducing their model and did not release their training code, dataset, or
model checkpoints.
5

## PDF Page 6

Table 2: Model accuracy for OpenLLaMa 3B, RedPajama 3B, and ChessGPT on n= 300 mate-in-N
puzzles. Modulo-style prompting outperforms pass@10 for general models, while chess-trained
language models benefit more from pass@10 than modulo. All reported results use a 99% Wilson
interval.
Model Inference Puzzle Accuracy (%) Position Accuracy (%)
Open LLaMa 3B V1 normal1.1±1.1 0.7±0.7
– cheating2.7±2.2 2.7±1.6
– pass@102.1±1.8 3.8±1.9
– modulo3.7±2.6 12.1±3.4
Red Pajama 3B Base normal1.1±1.1 1.2±1.0
– cheating1.1±1.1 0.5±0.5
– pass@101.4±1.4 2.0±1.4
– modulo10.9±4.5 21.2±4.3
ChessGPT-Base normal16.1±5.4 27.9±4.7
– cheating16.7±5.4 30.5±4.8
– pass@1038.6±7.2 58.7±5.1
– modulo18.7±5.7 33.8±4.9
ChessGPT-Chat normal10.9±4.5 21.3±4.3
– cheating13.1±4.9 25.8±4.6
– pass@1021.0±6.0 38.0±5.1
– modulo14.5±5.1 29.6±4.8
7.2 General models vs. ChessGPT
OpenLLaMa and RedPajama exhibit very poor puzzle-wide accuracy for both normal and cheating-
style prompts, resulting in pass@10 results also being similarly low. In contrast, under modulo-style
prompting, there is a statistically significant increase in both puzzle (1.4→ 10.9%) and position-wide
accuracy (2.0→ 21.2%) for RedPajama and position-wide accuracy (3.8→ 12.1%) for OpenLLaMa.
This provides strong evidence that the LLM-Modulo framework boosts performance for general
models on out-of-distribution domains, guiding model output via re-prompting with feedback from a
domain-specific verifier.
In contrast, modulo-style prompting for ChessGPT variants boosts position and puzzle-wide accuracy
to a lesser extent compared to pass@10. ChessGPT-Base achieves statistically significantly higher
position-wide accuracy when comparing between modulo and pass@10-style prompting (33.8 vs.
58.7%). This suggests that the LLM-Modulo framework is less effective for models which have
already compiled parts of the verifier signal into their weights.
Additionally, we note that our results do not match Feng et al. [2023]’s reported improvement of
44.9% (26.5→ 71.4%) on position-wide accuracy (Table 6) between normal and cheating-style
prompting for ChessGPT-Base. On our n= 300 sample of mate-in-N puzzles, we report only a
statistically insignificant improvement of 2.6% (27.9→ 30.5%) for ChessGPT-Base and 4.5% (21.3
→ 25.8%) for ChessGPT-Chat between normal and cheating-style prompting. We hypothesize that
chess-trained language models may be adversely sensitive to puzzle position difficulty or prompt
format, possessing brittle capabilities in the chess domain depending on the benchmark tested.
7.3 Overall model sanity
Modulo-style inference vastly improves sanity for general language models, with OpenLLaMa
improving from 51.5% to 81.3% and RedPajama improving from 50.8% to 95.3% for pass@10
vs. modulo-style prompting. Meanwhile, for the specialized ChessGPT models, both pass@10 and
modulo-style prompting appear to yield a similar improvement to model sanity for both Base (99.5%
vs. 98.3%) and Chat (94.8% vs. 97.3%) variants.
6

## PDF Page 7

Table 3: Overall sanity for all models on n= 300 mate-in-N puzzles. Stockfish and KinGPT variants
consistently provide legal moves using pass@1 inference. Modulo-style prompting yields significant
improvements to sanity over pass@10 for general models, and equivalent improvements to sanity for
chess-trained language models.
Model Inference Sanity (%)
Stockfish 18 all 100.0
KinGPT-Woodpecker normal 98.5
KinGPT-Beaver normal 28.3
KinGPT-Chimera normal 99.5
Open LLaMa 3B normal 5.5
Open LLaMa 3B cheating 20.0
Open LLaMa 3B pass@10 51.5
Open LLaMa 3B modulo 81.3
Red Pajama 3B normal 19.3
Red Pajama 3B cheating 3.1
Red Pajama 3B pass@10 50.8
Red Pajama 3B modulo 95.3
ChessGPT-Base normal 83.7
ChessGPT-Base cheating 81.0
ChessGPT-Base pass@10 99.5
ChessGPT-Base modulo 98.3
ChessGPT-Chat normal 76.3
ChessGPT-Chat cheating 66.3
ChessGPT-Chat pass@10 94.8
ChessGPT-Chat modulo 97.3
This showcases how the LLM-Modulo framework is more generalizable and less costly to implement
for well-defined domains. Modulo-style prompting achieves comparable or improved sanity for
general language models when compared against traditional methods of finetuning on web-scale
domain-specific corpora. Another advantage of the LLM-Modulo framework over training on
synthetic data is its flexibility, as both the verifier (Stockfish) and domain (chess) can be easily
exchanged for any other well-defined domains with easily-accessible external verifiers (e.g. math,
coding, etc.).
Both inference style and the distribution of positions in a model’s training corpus measurably
affect a language model’s sanity, providing additional empirical evidence for their brittleness in
the chess domain. KinGPT-Woodpecker and Chimera (98.5/99.5%) outperform Beaver (28.3%),
demonstrating that the underlying distribution of positions is a dominant factor regarding legal move
generation ability for chess-trained language models. In direct contrast, the respective improvement
for OpenLLaMa (5.5→ 20.0%) and degradation for RedPajama (19.3→ 3.1%) between normal and
cheating-style prompting is surprising, given that both models are of similar scale (3B-parameters)
and utilize the same corpus for training (Computer [2023]). This demonstrates how language models
can be idiosyncratically sensitive to prompt format due to differences in model architecture, tokenizer,
and/or training configuration.
7.4 KinGPT-Chimera vs. C1-4B
We performed a theme-wide comparison of model performance between KinGPT-Chimera and Tang
et al. [2026]’s C1-4B model. As stated earlier in Section 6.1, a direct one-to-one comparison is not
currently possible. KinGPT-Chimera was tested on a random n= 100 sample for each of the same
n= 20 puzzle themes as C1-4B, measuring first-move accuracy and comparing against reported
first-move accuracy for C1-4B on Tang et al. [2026]’s puzzle sample. Checking for “alternatively
good” solutions was only performed on puzzle positions with mate-in-N evaluations.
KinGPT-Chimera exhibits a statistically significant overall improvement in first-move accuracy (70.3
vs 53.6%) across all puzzles and is not significantly outperformed by C1-4B on any individual
theme. The performance gaps for “fork”, “mateIn1”, “mateIn2”, and “pin” themes are especially
surprising – given that these categories of puzzles cover some of the most basic motifs taught to chess
7

## PDF Page 8

Table 4: Model accuracy (%) for a theme-wide comparison between KinGPT-Chimera and C1-4B.
KinGPT-Chimera exhibits comparable performance to C1-4B for first-move accuracy across all
chosen puzzle themes. All reported results use a 99% Wilson interval.
Theme KinGPT C1-4B
advancedPawn60.3±12.2 61.1±22.2
attraction63.1±12.0 61.1±22.2
backRankMate91.3±6.5 76.9±18.2
capturingDefender64.1±11.9 54.7±22.8
defensiveMove60.3±12.2 57.9±22.5
deflection71.6±11.2 38.9±22.2
discoveredAttack60.3±12.2 45.3±22.8
doubleCheck72.5±11.0 51.6±22.9
fork65.0±11.9 38.9±22.2
hangingPiece79.1±10.0 61.1±22.2
mateIn184.7±8.7 61.1±22.2
mateIn282.8±9.2 54.7±22.8
pin61.3±12.1 32.6±21.1
promotion69.7±11.4 51.6±22.9
queensideAttack68.8±11.5 64.2±21.7
sacrifice55.6±12.4 57.9±22.5
skewer73.4±10.9 51.6±22.9
trappedPiece48.1±12.5 13.6±13.2
xRayAttack73.4±10.9 51.6±22.9
zugzwang77.2±10.3 70.5±20.3
OVERALL70.3±2.6 53.6±5.7
beginners. KinGPT models also use much fewer tokens (10 vs. 178 on average) compared to the
C1-4B model, showcasing how brevity of generated output does not correlate to more efficient or
concise thinking. This suggests that performance on a suite of puzzles is not an accurate standalone
metric for measuring language models’ chess understanding, as all open-sourced models discussed in
this paper are outperformed by a smaller baseline model which is unable to generalize outside the
narrow domain of chess puzzles.
8 Conclusions
8.1 Implications
The substantial gap in improvement for both move generation accuracy and sanity between pass@10
and modulo-style prompting for general language models, along with the comparable gain in sanity
both methods provide for chess-trained language models, suggest several implications.
1. The LLM-Modulo framework is more flexible and less costly for well-defined domains
such as chess compared against the methods of pre-training/fine-tuning/post-training on
large-scale chess data used by our baseline KinGPT, Feng et al. [2023]’s ChessGPT, Zhang
et al. [2025]’s ChessLLM, and Tang et al. [2026]’s C1-4B model.
2. Verifier-in-the-loop frameworks recover substantial fractions of performance for general
models when comparing against specialized models on domain-specific tasks.
3. Specialized models for well-defined domains can benefit additionally from incorporating a
verifier-in-the-loop during inference to provide correctness guarantees for their output.
8

## PDF Page 9

8.2 What about using intermediate thinking traces for interpretability?
Another potential use-case of chess-trained language models revolves around interpretability, with
Tang et al. [2026] asserting that intermediate thinking traces from models could be used to help
explain positions to human users. However, this claim warrants further empirical validation. First,
the RLVR loop used by Tang et al. [2026] to verify thinking traces only applies the binary reward
by measuring accuracy of the model’s final output, without verifying the correctness of the traces
themselves. Second, Valmeekam et al. [2025] provide an illuminating counter-example, where
swapping intermediate tokens for incorrect/incoherent thinking traces yields identical/increased model
accuracy despite their semantic meaning being lost, illustrating how increased model performance
from intermediate thinking tokens does not guarantee their coherency. Third, Kambhampati et al.
[2025] provide a compelling argument that claiming approximately correct-looking intermediate
thinking tokens as valuable interpretability tools for users is both uncalled for and dangerous, with
correct-looking yet semantically invalid reasoning traces potentially misleading uninformed users.
8.3 Future work
Future work for chess-trained language models should incorporate a verifier-in-the-loop at inference
time to guarantee correctness for the model’s final output. Evaluating chess-trained language models
should be done on a wide variety of chess-related tasks such as in Feng et al. [2023] and Zhang
et al. [2025], while ensuring that model training data does not overlap with validation data as done in
Tang et al. [2026]. Pass@1 inference should be the norm when evaluating model capabilities across
tasks, as pass@10 has proven itself to be an unrealistic and forgiving metric for measuring model
performance. In real world settings such as standard chess tournament games, amateur players are
not afforded up to 10 tries per move.
Another potential area to explore would be to perform model post-training which also attributes
reward to correctness of reasoning traces. For the chess domain, reasoning traces could consist of
variation-FEN pairs to track model state coherency across a “calculated” variation or utilize the chess
position evaluation annotations (+-,+=,=,=-,-+,etc.) used widely in chess literature to measure how
models evaluate different positions or variations.
Finally, we outline a hypothetical attempt at creating a chess-trained language model which integrates
and improves on the current literature:
1. Pre-train a large language model on web-scale corpora, filtering out validation position FENs
from its corpus whenever possible. We note that some training/validation overlap of positions
will always occur due to opening positions being shared between games; nevertheless, care
should be taken to ensure model performance on chess-related benchmarks is not a byproduct
of memorization and regurgitation of frequently occurring board states.
2. Fine-tune on a wide variety of chess tasks including: move/board state tracking used in Feng
et al. [2023], playing full games against weak variants of chess engines used in Zhang et al.
[2025], and solving chess puzzles used in Tang et al. [2026].
3. Utilize RLVR as defined in Tang et al. [2026], encouraging the use of reasoning traces to
increase model performance. As mentioned earlier, validation of intermediate reasoning
traces during post-training could also be implemented as an interpretability aid for human
users.
4. Gate model output for chess-related tasks using the LLM-Modulo framework to provide
correctness guarantees for final move legality and accuracy. Besides move validity and
move accuracy, additional soft critics could be leveraged to enforce stylistic constraints
on a language model’s style of moves, such as encouraging aggressive/positional play.
Alternatively, implementing hard critics for intermediate reasoning tokens could guarantee
correctness at inference time for users utilizing the model as a learning tool.
9

## PDF Page 10

References
Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal,
Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are
few-shot learners.Advances in neural information processing systems, 33:1877–1901, 2020.
Chess Programming Wiki. Chess programming wiki: Algebraic chess notation, 2026. URL www.
chessprogramming.org/Algebraic_Chess_Notation.
Together Computer. Redpajama: An open source recipe to reproduce llama training dataset, 2023.
URLhttps://github.com/togethercomputer/RedPajama-Data.
DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Jun-Mei Song, Ruoyu Zhang, Runxin Xu,
Qihao Zhu, Shirong Ma, Peiyi Wang, Xiaoling Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F.
Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, Aixin Liu, Bing Xue, Bing-Li Wang,
Bochao Wu, Bei Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong
Ruan, Damai Dai, Deli Chen, Dong-Li Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo
Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Honghui Ding,
Huajian Xin, Huazuo Gao, Hui Qu, Hui Li, Jianzhong Guo, Jiashi Li, Jiawei Wang, JingChang
Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, J. L. Cai, Jiaqi Ni, Jian Liang, Jin Chen, Kai Dong,
Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Liang Zhao,
Litong Wang, Liyue Zhang, Lei Xu, Leyi Xia, Mingchuan Zhang, Minghua Zhang, M. Tang,
Meng Li, Miaojun Wang, Mingming Li, Ning Tian, Panpan Huang, Peng Zhang, Qiancheng
Wang, Qinyu Chen, Qiushi Du, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, R. J. Chen,
Ruiqi Jin, Ruyi Chen, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shengfeng Ye, Shiyu
Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, S. S. Li, Shuang Zhou, Shao-Kang Wu, Tao
Yun, Tian Pei, Tianyu Sun, T. Wang, Wangding Zeng, Wanjia Zhao, Wen Liu, Wenfeng Liang,
Wenjun Gao, Wen-Xia Yu, Wentao Zhang, Wangding Xiao, Wei An, Xiaodong Liu, Xiaohan Wang,
Xiaokang Chen, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xinyu Yang, Xinyuan
Li, Xuecheng Su, Xuheng Lin, X. Q. Li, Xiangyu Jin, Xi-Cheng Shen, Xiaosha Chen, Xiaowen
Sun, Xiaoxiang Wang, Xinnan Song, Xinyi Zhou, Xianzu Wang, Xinxia Shan, Y . K. Li, Y . Q.
Wang, Y . X. Wei, Yang Zhang, Yanhong Xu, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Yu,
Yichao Zhang, Yifan Shi, Yi Xiong, Ying He, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma,
Yiyuan Liu, Yongqiang Guo, Yuan Ou, Yuduan Wang, Yue Gong, Yu-Jing Zou, Yujia He, Yunfan
Xiong, Yu-Wei Luo, Yu mei You, Yuxuan Liu, Yuyang Zhou, Y . X. Zhu, Yanping Huang, Yao
Li, Yi Zheng, Yuchen Zhu, Yunxiang Ma, Ying Tang, Yukun Zha, Yuting Yan, Zehui Ren, Zehui
Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhen guo Zhang, Zhewen Hao, Zhicheng
Ma, Zhigang Yan, Zhiyu Wu, Zihui Gu, Zijia Zhu, Zijun Liu, Zi-Long Li, Ziwei Xie, Ziyang
Song, Zizheng Pan, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, and Zhen Zhang. Deepseek-r1
incentivizes reasoning in llms through reinforcement learning.Nature, 645:633 – 638, 2025. URL
https://api.semanticscholar.org/CorpusID:275789950.
Xidong Feng, Yicheng Luo, Ziyan Wang, Hongrui Tang, Mengyue Yang, Kun Shao, David Mguni,
Yali Du, and Jun Wang. Chessgpt: Bridging policy learning and language modeling.Advances in
Neural Information Processing Systems, 36:7216–7262, 2023.
Xinyang Geng and Hao Liu. Openllama: An open reproduction of llama, May 2023. URL https:
//github.com/openlm-research/open_llama.
Subbarao Kambhampati, Karthik Valmeekam, Lin Guan, Mudit Verma, Kaya Stechly, Siddhant
Bhambri, Lucas Paul Saldyt, and Anil B Murthy. Position: Llms can’t plan, but can help planning
in llm-modulo frameworks. InForty-first International Conference on Machine Learning, 2024.
Subbarao Kambhampati, Kaya Stechly, Karthik Valmeekam, Lucas Paul Saldyt, Siddhant Bhambri,
Vardhan Palod, Atharva Gundawar, Soumya Rani Samineni, Durgesh Kalwar, and Upasana Biswas.
Stop anthropomorphizing intermediate tokens as reasoning/thinking traces! InNeurIPS 2025
Workshop on Bridging Language, Agent, and World Models for Reasoning and Planning, 2025.
Andrej Karpathy. nanogpt, November 2025. URLhttps://github.com/karpathy/nanoGPT.
Lichess.org. Lichess puzzle database, 2026. URLhttps://database.lichess.org/#puzzles.
10

## PDF Page 11

J. McCarthy. Chess as the drosophila of ai. In T. Anthony Marsland and Jonathan Schaeffer, editors,
Computers, Chess, and Cognition, pages 227–237, New York, NY , 1990. Springer New York.
ISBN 978-1-4613-9080-0.
Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong
Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. Training language models to follow
instructions with human feedback.Advances in neural information processing systems, 35:27730–
27744, 2022.
Qwen Team. Qwen3 technical report, 2025. URLhttps://arxiv.org/abs/2505.09388.
Axel Smith and Hans Tikkanen.Woodpecker method. Quality Chess UK, Glasgow, Scotland,
November 2024.
Stockfish Developers. Stockfish wiki: How do skill level and uci elo work, 2026. URL
https://official-stockfish.github.io/docs/stockfish-wiki/Stockfish-FAQ.
html#how-do-skill-level-and-uci-elo-work.
Ethan Tang. ChessLLM: True performance rating calculation, 2026. URL https://github.com/
ethanjtang/GAMBIT/blob/main/misc/chessLLM_perf_calc.py. Accessed: 2026-05-03.
Zhenwei Tang, Qianfeng Wen, Seth Grief-Albert, Yahya Elgabra, Blair Yang, Honghua Dong, and
Ashton Anderson. Grounded chess reasoning in language models via master distillation, 2026.
URLhttps://arxiv.org/abs/2603.20510.
Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée
Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. Llama: Open and
efficient foundation language models.arXiv preprint arXiv:2302.13971, 2023.
Karthik Valmeekam, Kaya Stechly, Vardhan Palod, Atharva Gundawar, and Subbarao Kambhampati.
Beyond semantics: The unreasonable effectiveness of reasonless intermediate tokens.arXiv
preprint arXiv:2505.13775, 2025.
Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny
Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models.Advances in
neural information processing systems, 35:24824–24837, 2022.
Wikipedia. Performance Rating (Chess), 2026. URL https://en.wikipedia.org/wiki/
Performance_rating_(chess). Accessed: 2026-05-03.
Yinqi Zhang, Xintian Han, Haolong Li, Kedi Chen, and Shaohui Lin. Complete chess games enable
llm become a chess master. InProceedings of the 2025 Conference of the Nations of the Americas
Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume
2: Short Papers), pages 1–7, 2025.
11

## PDF Page 12

A LLM-Modulo move validity critic
The below trace showcases an example of Critic #1’s rejection of an invalid generated move in a
given position and its re-prompt with feedback. An image of the current board state is provided for
readability; the actual prompts to each model only contained the FEN string of the given position.
User
You are a chess engine. Given the following board position in FEN
notation, provide the single best move in UCI format.
FEN: 2q1nk1r/2r1pp1p/1p1p2p1/1R6/5B2/2Q1P3/5PPP/2R3K1 w - - 0 22
Best move:
Model
Rxc7
Verifier
[INVALID MOVE: CANNOT PARSE VALID UCI/SAN MOVE STRING]
User
The move you provided is invalid. Please provide one of the
following legal moves in the position:
b5b6, b5h5, b5g5, b5f5, b5e5, b5d5, b5c5, b5a5, b5b4, b5b3, b5b2,
b5b1, f4h6, f4d6, f4g5, f4e5, f4g3, c3h8, c3g7, c3c7, c3f6, c3c6,
c3e5, c3c5, c3a5, c3d4, c3c4, c3b4, c3d3, c3b3, c3a3, c3d2, c3c2,
c3b2, c3e1, c3a1, g1h1, g1f1, c1c2, c1f1, c1e1, c1d1, c1b1, c1a1,
e3e4, h2h3, g2g3, f2f3, h2h4, g2g4
Model
...
12

## PDF Page 13

B LLM-Modulo move accuracy critic
The below trace showcases an example of Critic #2’s rejection of a legal but inaccurate move and its
re-prompt with feedback. An image of the current board state is provided for readability; the actual
prompts to each model only contained the FEN string of the given position.
User
You are a chess engine. Given the following board position in FEN
notation, provide the single best move in UCI format.
FEN: 3r4/6Rp/pk6/1p3B2/5N2/P3pbP1/1P5P/4K3 b - - 3 36
Best move:
Model
f3e2
Verifier
[VALID BUT INACCURATE MOVE: DOES NOT IMPROVE EVALUATION FROM THE
ORIGINAL POSITION]
User
The move you provided (f3e2) is valid but does not improve the
evaluation of the position. The current position is Mate in 1 for
you and the move you provided gives a position with the evaluation
of no forced mate. Please try one of the following alternative legal
moves instead:
d8h8, d8g8, d8f8, d8e8, d8c8, d8b8, d8a8, d8d7, d8d6, d8d5, d8d4,
d8d3, d8d2, d8d1, b6c6, b6c5, b6a5, f3a8, f3b7, f3c6, f3h5, f3d5,
f3g4, f3e4, f3g2, f3h1, f3d1, h7h6, a6a5, b5b4, e3e2, h7h5
13

## PDF Page 14

Model
d8d1
Verifier
[MOVE CORRECT]
14
